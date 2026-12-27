// g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread test_p14_server.cpp -o test_p14_server
#include "p14_server.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace {
using namespace std::chrono_literals;
constexpr size_t half_bytes = 88'408'064, output_bytes = 2'048'000;
constexpr size_t index_offset = 83'918'848, index_bytes = 4'194'304;
using Header = std::array<uint8_t, 56>;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct SocketPath {
    std::string dir, path;
    SocketPath() {
        const char* tmp = std::getenv("TMPDIR");
        dir = std::string(tmp ? tmp : ".") + "/p14.XXXXXX";
        check(mkdtemp(dir.data()) != nullptr, "mkdtemp");
        path = dir + "/peer";
    }
    ~SocketPath() { ::unlink(path.c_str()); ::rmdir(dir.c_str()); }
};

struct Client {
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    explicit Client(const std::string& path, bool bound=false, uint64_t first=18) {
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        check(path.size() < sizeof(address.sun_path), "fixture path length");
        std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
        const timeval timeout{5, 0};
        check(fd >= 0 && ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0 &&
              ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0 &&
              ::connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "connect");
        uint8_t hello[8];
        read(hello, sizeof(hello));
        if (first != 18) {
            // TFP14UP4: first layer, bound flag, edit identity (u64 each)
            check(!std::memcmp(hello, "TFP14UP4", 8), "boot acknowledgement for another first layer");
            uint8_t fields[24];
            read(fields, sizeof(fields));
            auto le = [&](unsigned at) { uint64_t v = 0; for (unsigned i = 0; i < 8; ++i) v |= uint64_t(fields[at + i]) << (8 * i); return v; };
            check(le(0) == first && le(8) == uint64_t(bound) && le(16) == (bound ? 0x0807060504030201 : 0), "UP4 fields");
            return;
        }
        check(!std::memcmp(hello, bound ? "TFP14UP3" : "TFP14UP2", 8), "boot acknowledgement");
        if(bound) {
            read(hello, sizeof(hello));
            check(!std::memcmp(hello, "\x01\x02\x03\x04\x05\x06\x07\x08", 8), "pack edit identity");
        }
    }
    explicit Client(uint16_t port) : fd(::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0)) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(port);
        check(fd >= 0 && ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "TCP connect");
    }
    ~Client() { ::close(fd); }
    void send(const void* p, size_t size) const {
        auto* bytes = static_cast<const uint8_t*>(p);
        while (size) {
            const auto n = ::send(fd, bytes, size, MSG_NOSIGNAL);
            check(n > 0, "send");
            bytes += n;
            size -= n;
        }
    }
    void read(void* p, size_t size) const {
        auto* bytes = static_cast<uint8_t*>(p);
        while (size) {
            const auto n = ::recv(fd, bytes, std::min(size, size_t{49'153}), 0);
            check(n > 0, "read");
            bytes += n;
            size -= n;
        }
    }
    void closed_without_reply() const {
        uint8_t byte;
        const auto n = ::recv(fd, &byte, 1, 0);
        check(n == 0 || (n < 0 && errno == ECONNRESET), "expected close without reply");
    }
};

Header request(uint64_t gen, uint64_t id, uint64_t start = 0,
               uint64_t slot = 0x2827262524232221, uint64_t base = 0x3837363534333231,
               uint64_t count = 4096) {
    Header h{};
    std::memcpy(h.data(), "TFP14IN2", 8);
    size_t k = 8;
    for (auto value : {gen, id, slot, base, start, count})
        for (unsigned shift = 0; shift < 64; shift += 8) h[k++] = value >> shift;
    return h;
}

void header(const Client& c, const Header& h) {
    c.send(h.data(), 7);
    c.send(h.data() + 7, h.size() - 7);
}

void half(const Client& c, unsigned i, uint32_t first_index) {
    const std::array<uint8_t, 65'537> zero{};
    auto zeros = [&](size_t size) {
        while (size) {
            const size_t n = std::min(size, zero.size());
            c.send(zero.data(), n);
            size -= n;
        }
    };
    const uint8_t first = 0xf3 + i, last = 0xb5 + i;
    c.send(&first, 1);
    zeros(index_offset - 1);
    const uint8_t key[] = {uint8_t(first_index), uint8_t(first_index >> 8),
                           uint8_t(first_index >> 16), uint8_t(first_index >> 24)};
    c.send(key, sizeof(key));
    // Row zero has no visible keys. Mask the remainder of the first row.
    std::array<uint8_t, 511 * 4> masks;
    masks.fill(0xff);
    c.send(masks.data(), masks.size());
    zeros(index_bytes - sizeof(key) - masks.size());
    zeros(half_bytes - index_offset - index_bytes - 1);
    c.send(&last, 1);
}

void reply_header(const Client& c, Header expected) {
    std::memcpy(expected.data(), "TFP14OK2", 8);
    Header actual;
    c.read(actual.data(), actual.size());
    check(actual == expected, "stale or malformed reply identity");
}

void reply(const Client& c, const Header& expected, uint8_t batch, size_t size = output_bytes) {
    reply_header(c, expected);
    std::vector<uint8_t> body(size);
    c.read(body.data(), body.size());
    for (size_t i = 0; i < body.size(); ++i)
        check(body[i] == uint8_t(batch + i / 1'024'000 + i % 251), "reply content/order");
}

struct Backend {
    std::unique_ptr<uint8_t[]> inputs[2]{std::make_unique_for_overwrite<uint8_t[]>(half_bytes),
                                         std::make_unique_for_overwrite<uint8_t[]>(half_bytes)};
    std::vector<uint8_t> result = std::vector<uint8_t>(output_bytes);
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<std::string> events;
    bool fail_run = false;

    uint8_t* input(unsigned i) { return inputs[i].get(); }
    uint8_t* output() { return result.data(); }
    void reset() { record("reset"); }
    void upload(unsigned i) {
        check(input(i)[0] == 0xf3 + i && input(i)[half_bytes - 1] == 0xb5 + i,
              "upload missing complete, separate half");
        record(i ? "B" : "A");
    }
    void enqueue(unsigned i, uint64_t start) {
        upload(i);
        record("compute" + std::to_string(start + i * 2048));
    }
    void finish(uint64_t start) {
        record(std::to_string(start));
        if (fail_run) throw std::runtime_error("fixture error");
        for (size_t i = 0; i < result.size(); ++i)
            result[i] = uint8_t(start / 4096 + i / 1'024'000 + i % 251);
    }
    void drain() { record("drain"); }

    void record(std::string event) {
        const std::lock_guard lock(mutex);
        events.push_back(event);
        changed.notify_all();
    }
    void await(std::initializer_list<std::string> sequence) {
        std::unique_lock lock(mutex);
        check(changed.wait_for(lock, 5s, [&] { return events.size() >= sequence.size(); }),
              "backend sequence did not progress");
        if(!std::equal(sequence.begin(), sequence.end(), events.begin())) {
            for(const auto& event:events) std::fprintf(stderr,"%s ",event.c_str());
            throw std::runtime_error("backend order");
        }
    }
};

// A helper running L15..L19 (TF_DS_TAIL_FROM=15) greets TFP14UP4 and replies with five rings per half.
struct Layered : Backend {
    static constexpr size_t bytes = 2 * (2048 * 356 + 5 * 144 * 512 * 2);
    Layered() { result.resize(bytes); }
    int first_layer() const { return 15; }
    size_t output_bytes() const { return result.size(); }
};

void layered_boot() {
    static_assert(Layered::bytes == 2'932'736);
    for (bool bound : {false, true}) {
        SocketPath path;
        Layered b;
        std::optional<uint64_t> id;
        if (bound) id = 0x0807060504030201;
        p14::Server server(b, path.path.c_str(), 8192, id);
        Client rank(path.path, bound, 15);
        const auto h = request(0, 0), next = request(0, 1, 4096);
        header(rank,h); half(rank,0,UINT32_MAX); half(rank,1,1023); reply(rank,h,0,Layered::bytes);
        header(rank,next); half(rank,0,2047); half(rank,1,3071); reply(rank,next,1,Layered::bytes);
        b.await({"reset", "A", "compute0", "B", "compute2048", "0", "A", "compute4096", "B", "compute6144", "4096"});
    }
}

void bound_boot() {
    SocketPath path;
    Backend b;
    p14::Server server(b, path.path.c_str(), 4096, 0x0807060504030201);
    Client rank(path.path, true);
    const auto h = request(0, 0);
    header(rank,h); half(rank,0,UINT32_MAX); half(rank,1,1023); reply(rank,h,0);
    b.await({"reset", "A", "compute0", "B", "compute2048", "0"});
}

// A reconnect must never start a second request on the same helper mappings.
void boot_restart() {
    SocketPath path;
    Backend b;
    {
        p14::Server server(b, path.path.c_str(), 8192);
        { Client rank(path.path); header(rank, request(9, 1)); half(rank, 0, UINT32_MAX); b.await({"reset", "A", "compute0"}); }
        b.await({"reset", "A", "compute0", "drain"});
        int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        sockaddr_un addr{}; addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, path.path.c_str(), path.path.size()+1);
        const int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        ::close(fd);
        check(rc != 0, "old helper accepted rank reconnect");
        const auto until = std::chrono::steady_clock::now()+5s;
        while (!server.ended() && std::chrono::steady_clock::now()<until) std::this_thread::yield();
        check(server.ended(), "decode owner not told to exit");
    }
    Backend fresh;
    p14::Server server(fresh, path.path.c_str(), 8192);
    Client rank(path.path);
    for (uint64_t gen : {1,2}) {
        const auto frame = request(gen, 1);
        header(rank, frame); half(rank, 0, UINT32_MAX); half(rank, 1, 1023); reply(rank, frame, 0);
    }
    fresh.await({"reset", "A", "compute0", "B", "compute2048", "0", "reset", "A", "compute0", "B", "compute2048", "0"});
}

// EOF after a complete response must also fence the owner's queues. A
// healthy reply is not the teardown barrier for a boot.
void clean_eof() {
    SocketPath path;
    Backend b;
    {
        p14::Server server(b, path.path.c_str(), 4096);
        Client rank(path.path);
        const auto h = request(7, 0);
        header(rank,h); half(rank,0,UINT32_MAX); half(rank,1,1023); reply(rank,h,0);
        ::shutdown(rank.fd, SHUT_WR);
        rank.closed_without_reply();
    }
    check(!b.events.empty() && b.events.back()=="drain", "clean EOF left queues unfenced");
}

void ordering() {
    SocketPath path;
    Backend b;
    p14::Server server(b, path.path.c_str(), 8192);
    const uint64_t gen = 0x0807060504030201, id = 0x1817161514131211;
    Client c(path.path);
    const auto first = request(gen, id), second = request(gen, id + 1, 4096);
    header(c, first);
    half(c, 0, UINT32_MAX); // -1 is the only valid key at row zero.
    b.await({"reset", "A", "compute0"}); // No B bytes have even been sent yet.
    uint8_t byte;
    check(::recv(c.fd, &byte, 1, MSG_DONTWAIT) < 0 && errno == EAGAIN, "partial reply before B");
    half(c, 1, 1023);
    reply(c, first, 0);
    header(c, second);
    half(c, 0, 2047);
    half(c, 1, 3071);
    reply(c, second, 1);
    header(c, request(gen, id + 2, 8192));
    c.closed_without_reply();
    b.await({"reset", "A", "compute0", "B", "compute2048", "0", "A", "compute4096", "B", "compute6144", "4096"});
}

void reject_bad_identities() {
    SocketPath path;
    Backend b;
    auto bad_magic = request(100, 8);
    bad_magic[0] = 'X';
    for (const auto h : {bad_magic, request(100, 8, 0, 0, 0, 4095), request(100, 8, 4096)}) {
        p14::Server server(b, path.path.c_str(), 8192);
        Client c(path.path);
        header(c, h);
        c.closed_without_reply();
    }
    const std::array bad_next{request(101, 9, 4096), request(101, 8, 4096),
                              request(102, 9, 4096, 0), request(103, 9, 4096, 0x2827262524232221, 0),
                              request(104, 9, 0), request(105, 0, 4096)};
    for (unsigned i = 0; i < bad_next.size(); ++i) {
        p14::Server server(b, path.path.c_str(), 8192);
        Client c(path.path);
        const auto good = request(100 + i, i == 5 ? UINT64_MAX : 8);
        header(c, good);
        half(c, 0, UINT32_MAX);
        half(c, 1, 1023);
        reply(c, good, 0);
        header(c, bad_next[i]);
        c.closed_without_reply();
    }
}

void recover_failed_batches() {
    SocketPath path;
    Backend b;
    { // Every disconnect requires another helper, including a partial header.
        p14::Server server(b, path.path.c_str(), 4096);
        Client c(path.path);
        c.send(request(9, 0).data(), 51);
        ::shutdown(c.fd, SHUT_WR);
        c.closed_without_reply();
    }
    {
        p14::Server server(b, path.path.c_str(), 4096);
        Client c(path.path);
        header(c, request(0, 0));
        half(c, 0, 0); // Future key in A: no uploads.
        c.closed_without_reply();
    }
    {
        p14::Server server(b, path.path.c_str(), 4096);
        Client c(path.path);
        header(c, request(1, 0));
        half(c, 0, UINT32_MAX);
        b.await({"drain", "drain", "reset", "A", "compute0"});
        c.send("partial B", 9);
    }
    b.await({"drain", "drain", "reset", "A", "compute0", "drain"});

    {
        p14::Server server(b, path.path.c_str(), 4096);
        Client c(path.path);
        header(c, request(2, 0));
        half(c, 0, UINT32_MAX);
        half(c, 1, 1024); // B must be validated against B's row base.
        c.closed_without_reply();
    }
    {
        p14::Server server(b, path.path.c_str(), 4096);
        Client c(path.path);
        const auto h = request(3, 0);
        header(c, h);
        half(c, 0, UINT32_MAX);
        half(c, 1, 1023);
        reply(c, h, 0);
    }
    b.await({"drain", "drain", "reset", "A", "compute0", "drain", "reset", "A", "compute0", "drain", "reset", "A", "compute0", "B", "compute2048", "0", "drain"});
}

void shutdown_and_ownership() {
    SocketPath path;
    Backend b;
    using Server = p14::Server<Backend>;
    auto server = std::make_unique<Server>(b, path.path.c_str(), 4096);
    {
        bool refused = false;
        try { Server duplicate(b, path.path.c_str(), 4096); }
        catch (const std::system_error& e) { refused = e.code().value() == EADDRINUSE; }
        check(refused, "existing listener not preserved");
    }
    {
        Client c(path.path);
        header(c, request(0, 0));
        half(c, 0, UINT32_MAX);
        b.await({"reset", "A", "compute0"});
        c.send("B", 1);
        server.reset(); // Client remains connected and will not send the rest.
        c.closed_without_reply();
        b.await({"reset", "A", "compute0", "drain"});
        check(::access(path.path.c_str(), F_OK) != 0 && errno == ENOENT, "owned path left behind");
    }
    server = std::make_unique<Server>(b, path.path.c_str(), 4096);
    {
        Client c(path.path);
        const auto h = request(0, 0);
        header(c, h);
        half(c, 0, UINT32_MAX);
        half(c, 1, 1023);
        reply_header(c, h); // Peer leaves the 2 MB reply unread, filling the send queue.
        server.reset();
        // Read queued bytes to EOF; a shutdown that waits for full send would hang above.
        std::array<uint8_t, 8192> data{};
        size_t received = 0;
        ssize_t n;
        while ((n = ::recv(c.fd, data.data(), data.size(), 0)) > 0) received += n;
        check(n == 0 && received < output_bytes, "shutdown did not interrupt reply");
        b.await({"reset", "A", "compute0", "drain", "reset", "A", "compute0", "B", "compute2048", "0", "drain"});
    }
    server = std::make_unique<Server>(b, path.path.c_str(), 4096);
    check(::unlink(path.path.c_str()) == 0, "replace original socket");
    auto replacement = std::make_unique<Server>(b, path.path.c_str(), 4096);
    server.reset();
    Client c(path.path); // The old idle listener must not unlink its replacement.
}

void tcp_pipeline() {
    Backend b;
    check(!::setenv("TF_DS_TAIL_TOKEN", "test", 1), "token");
    p14::Server server(b, "tcp://127.0.0.1:0", 3*4096);
    const auto port = server.tcp_port();
    const char auth[] = "TFP14TK1\x04\0\0\0\0\0\0\0";
    {
        Client stranger(port);
        stranger.send(auth, 16);
        stranger.send("nope", 4);
        stranger.closed_without_reply();
    }
    Client rank(port);
    const int small = 65536;
    check(!::setsockopt(rank.fd, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small)), "TCP receive buffer");
    rank.send(auth, 16);
    rank.send("test", 4);
    char hello[8];
    rank.read(hello, sizeof(hello));
    check(!std::memcmp(hello, "TFP14UP2", 8), "TCP admission");
    // Deliberately fill the return path. The backend must finish all three
    // batches before the client begins to drain their distinct snapshots.
    for (unsigned i = 0; i < 3; ++i) {
        header(rank, request(1, i, 4096*i));
        half(rank, 0, UINT32_MAX);
        half(rank, 1, 1023);
    }
    b.await({"reset", "A", "compute0", "B", "compute2048", "0",
             "A", "compute4096", "B", "compute6144", "4096",
             "A", "compute8192", "B", "compute10240", "8192"});
    for (unsigned i = 0; i < 3; ++i) reply(rank, request(1, i, 4096*i), i);
}

void backend_failure() {
    SocketPath path;
    Backend b;
    b.fail_run = true;
    p14::Server server(b, path.path.c_str(), 4096);
    Client c(path.path);
    header(c, request(0, 0));
    half(c, 0, UINT32_MAX);
    half(c, 1, 1023);
    c.closed_without_reply();
    b.await({"reset", "A", "compute0", "B", "compute2048", "0", "drain"});
}
} // namespace

int main() {
    try {
        clean_eof();
        bound_boot();
        layered_boot();
        boot_restart();
        ordering();
        reject_bad_identities();
        recover_failed_batches();
        shutdown_and_ownership();
        backend_failure();
        tcp_pipeline();
        std::puts("P14 AF_UNIX and TCP integration tests passed (10 scenarios)");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "P14 test: %s\n", e.what());
        return 1;
    }
}