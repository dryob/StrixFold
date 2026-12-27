#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

#include <fcntl.h>
#include <poll.h>
#include <netdb.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace p14 {
// Wire layout shared with zig/src/families/dsv41/tail_ipc.zig.
inline constexpr uint64_t half_rows = 2048, batch_rows = 2 * half_rows;
inline constexpr size_t half_input_bytes = 88'408'064, output_bytes = 2'048'000;
inline constexpr uint64_t legacy_first = 18;
// A backend that runs another first layer (15..17) says so; the reply grows by one window ring per layer.
template<class B> size_t reply_bytes(const B& b) {
    if constexpr (requires { b.output_bytes(); }) return b.output_bytes(); else return output_bytes;
}
template<class B> uint64_t first_layer(const B& b) {
    if constexpr (requires { b.first_layer(); }) return uint64_t(b.first_layer()); else return legacy_first;
}

namespace detail {
class Fd {
    int fd_ = -1;
public:
    Fd() = default;
    explicit Fd(int fd) : fd_(fd) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { if (fd_ >= 0) ::close(fd_); }
    int get() const { return fd_; }
    void set(int fd) { fd_ = fd; } // Initialize an empty owner.
};

[[noreturn]] inline void sys_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

class Listener {
    Fd parent_, socket_;
    std::string name_;
    std::optional<struct stat> owned_;
public:
    void open_tcp(const std::string& endpoint) {
        const auto sep = endpoint.rfind(':');
        if (sep == std::string::npos) throw std::invalid_argument("P14: expected tcp://host:port");
        addrinfo hints{}, *address = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        const int rc = ::getaddrinfo(endpoint.substr(0, sep).c_str(), endpoint.c_str() + sep + 1, &hints, &address);
        if (rc) throw std::runtime_error(::gai_strerror(rc));
        const std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> owned(address, ::freeaddrinfo);
        socket_.set(::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
        if (socket_.get() < 0) sys_error("P14 TCP socket");
        const int one = 1;
        ::setsockopt(socket_.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(socket_.get(), address->ai_addr, address->ai_addrlen) < 0) sys_error("P14 TCP bind");
        if (::listen(socket_.get(), 1) < 0) sys_error("P14 TCP listen");
    }
    // Separate initialization allows RAII cleanup even if listen/chmod/thread creation fails.
    void open(const char* path) {
        sockaddr_un addr{};
        if (!path || !*path || std::strlen(path) >= sizeof(addr.sun_path))
            throw std::invalid_argument("P14: invalid Unix socket path");
        const std::string full(path);
        const auto slash = full.rfind('/');
        const auto parent = slash == std::string::npos ? "." : full.substr(0, slash ? slash : 1);
        name_ = slash == std::string::npos ? full : full.substr(slash + 1);
        if (name_.empty()) throw std::invalid_argument("P14: missing socket filename");

        parent_.set(::open(parent.c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (parent_.get() < 0) sys_error("P14 open socket directory");
        struct stat st{};
        if (::fstat(parent_.get(), &st) < 0) sys_error("P14 stat socket directory");
        if (st.st_uid != ::geteuid() || (st.st_mode & 07777) != 0700)
            throw std::invalid_argument("P14: Unix socket requires an owner-only 0700 directory");

        socket_.set(::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
        if (socket_.get() < 0) sys_error("P14 socket");
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, path, full.size() + 1);
        if (::bind(socket_.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0)
            sys_error("P14 bind"); // Never remove a pre-existing endpoint, even if stale.
        if (::fstatat(parent_.get(), name_.c_str(), &st, AT_SYMLINK_NOFOLLOW) < 0)
            sys_error("P14 stat socket");
        if (!S_ISSOCK(st.st_mode) || st.st_uid != ::geteuid())
            throw std::runtime_error("P14: socket path changed during bind");
        owned_ = st;
        if (::fchmodat(parent_.get(), name_.c_str(), 0600, 0) < 0) sys_error("P14 chmod socket");
        if (::listen(socket_.get(), 1) < 0) sys_error("P14 listen");
    }
    ~Listener() {
        struct stat st{};
        // Check the pathname inode while this listener still holds its bound socket.
        if (owned_ && ::fstatat(parent_.get(), name_.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 &&
            st.st_dev == owned_->st_dev && st.st_ino == owned_->st_ino)
            ::unlinkat(parent_.get(), name_.c_str(), 0);
    }
    int fd() const { return socket_.get(); }
};

using Header = std::array<uint8_t, 56>;
inline uint64_t field(const Header& header, size_t offset) {
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= uint64_t(header[offset + i]) << (8 * i);
    return value;
}

inline bool valid_indices(const uint8_t* input, uint64_t start) {
    static_assert(std::endian::native == std::endian::little, "P14 tensor byte order");
    constexpr size_t picks = 512;
    input += half_rows * (40'960 + 16); // HC and preweight planes precede L14 cidx.
    for (uint64_t row = 0; row < half_rows; ++row) {
        const uint64_t visible = (start + row + 1) / 2;
        for (size_t i = 0; i < picks; ++i, input += sizeof(uint32_t)) {
            uint32_t index;
            std::memcpy(&index, input, sizeof(index));
            if (index >= visible && index != UINT32_MAX) return false; // Only -1 is a mask.
        }
    }
    return true;
}
} // namespace detail

// Backend outlives Server; all calls below happen on the one worker thread.
// enqueue() submits one complete half without waiting. finish() fences the full reply;
// drain() must settle outstanding backend work after failures, before any buffer reuse.
// Shutdown interrupts socket I/O, not an executing backend call.
template<class Backend>
class Server {
    Backend& backend_;
    const uint64_t max_tokens_;
    const std::optional<uint64_t> edit_id_;
    detail::Listener listener_;
    std::string token_; // Only TCP has a client prelude.
    detail::Fd wake_;
    std::atomic<bool> stop_{false};
    std::thread worker_;
    std::atomic<bool> ended_{false}, failed_{false};

    bool ready(int fd, short events) const {
        pollfd p[2]{{wake_.get(), POLLIN, 0}, {fd, events, 0}};
        while (!stop_.load()) {
            const int n = ::poll(p, 2, -1);
            if (n > 0) return p[0].revents == 0;
            if (n < 0 && errno != EINTR) return false;
        }
        return false;
    }

    template<bool Write>
    bool transfer(int fd, uint8_t* bytes, size_t size) const {
        while (size && !stop_.load()) {
            const ssize_t n = Write ? ::send(fd, bytes, size, MSG_NOSIGNAL) : ::recv(fd, bytes, size, 0);
            if (n > 0) {
                bytes += n;
                size -= n;
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else if (n >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK) ||
                       !ready(fd, Write ? POLLOUT : POLLIN)) {
                return false;
            }
        }
        return size == 0;
    }

    bool authenticate(int fd) const {
        // Compare the length before reading the token. Never allocate from wire data.
        std::array<uint8_t, 16> frame{};
        if (!transfer<false>(fd, frame.data(), frame.size()) || std::memcmp(frame.data(), "TFP14TK1", 8))
            return false;
        uint64_t size = 0;
        for (unsigned i = 0; i < 8; ++i) size |= uint64_t(frame[8 + i]) << (8 * i);
        if (size != token_.size()) return false;
        std::string peer(token_.size(), '\0');
        if (!transfer<false>(fd, reinterpret_cast<uint8_t*>(peer.data()), peer.size())) return false;
        unsigned diff = 0;
        for (size_t i = 0; i < peer.size(); ++i) diff |= unsigned(peer[i] ^ token_[i]);
        return diff == 0;
    }

    // TCP streams can carry several requests before the client reads replies.
    // Own each completed image until sent. A full send buffer must not prevent
    // receiving the next input, or both endpoints could block in send().
    class Replies {
        Server& server_;
        int fd_;
        std::mutex mutex_;
        std::condition_variable changed_;
        std::deque<std::vector<uint8_t>> fifo_;
        bool done_ = false;
        std::thread writer_;
        void write() {
            for (;;) {
                std::unique_lock lock(mutex_);
                changed_.wait(lock, [&] { return done_ || !fifo_.empty(); });
                if (fifo_.empty()) return;
                auto bytes = std::move(fifo_.front());
                fifo_.pop_front();
                lock.unlock();
                if (!server_.template transfer<true>(fd_, bytes.data(), bytes.size())) {
                    ::shutdown(fd_, SHUT_RDWR); // wake the request reader
                    return;
                }
            }
        }
    public:
        Replies(Server& server, int fd) : server_(server), fd_(fd), writer_([this] { write(); }) {}
        ~Replies() {
            { std::lock_guard lock(mutex_); done_ = true; }
            changed_.notify_one();
            writer_.join();
        }
        void push(const detail::Header& header, const uint8_t* body, size_t size) {
            std::vector<uint8_t> frame(header.size() + size);
            std::memcpy(frame.data(), header.data(), header.size());
            std::memcpy(frame.data() + header.size(), body, size);
            { std::lock_guard lock(mutex_); fifo_.push_back(std::move(frame)); }
            changed_.notify_one();
        }
    };

    void serve(int fd) {
        std::optional<Replies> pending;
        if (!token_.empty()) pending.emplace(*this, fd);
        bool first = true;
        uint64_t generation = 0, slot = 0, base = 0, last_id = 0;
        uint64_t start = 0;
        detail::Header header;
        while (transfer<false>(fd, header.data(), header.size())) {
            const auto gen = detail::field(header, 8), id = detail::field(header, 16);
            const auto req_slot = detail::field(header, 24), req_base = detail::field(header, 32);
            // A fresh prompt, not a new rank. Reuse the connected boot owner
            // only after the previous full response has left this FIFO.
            if (!first && gen > generation && detail::field(header, 40) == 0) {
                first = true;
                start = 0;
            }
            if (std::memcmp(header.data(), "TFP14IN2", 8) ||
                detail::field(header, 48) != batch_rows || detail::field(header, 40) != start ||
                start > max_tokens_ - batch_rows)
                return;
            if (first) {
                generation = gen;
                slot = req_slot;
                base = req_base;
            } else if (gen != generation || req_slot != slot || req_base != base ||
                       last_id == UINT64_MAX || id != last_id + 1) {
                return;
            }

            for (unsigned i = 0; i < 2; ++i) {
                auto* in = backend_.input(i);
                if (!transfer<false>(fd, in, half_input_bytes) ||
                    !detail::valid_indices(in, start + i * half_rows) || stop_.load())
                    return;
                if (first && i == 0) backend_.reset();
                backend_.enqueue(i, start); // queue compute immediately, before receiving the next half
            }
            // Both halves accepted: complete the batch even if shutdown raced B.
            backend_.finish(start);
            auto* output = backend_.output();
            // Echo every identity byte unchanged and publish nothing before both halves complete.
            std::memcpy(header.data(), "TFP14OK2", 8);
            if (pending) pending->push(header, output, reply_bytes(backend_));
            else if (!transfer<true>(fd, header.data(), header.size()) ||
                     !transfer<true>(fd, output, reply_bytes(backend_))) return;
            first = false;
            start += batch_rows;
            last_id = id;
        }
    }

    void loop() {
        while (ready(listener_.fd(), POLLIN) && !stop_.load()) {
            detail::Fd peer(::accept4(listener_.fd(), nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC));
            if (peer.get() < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED) continue;
                std::perror("P14 accept");
                break;
            }
            if (!token_.empty() && !authenticate(peer.get())) continue;
            // One accepted rank per helper process. A queued second connection
            // cannot complete the boot handshake or touch this process's slab.
            ::shutdown(listener_.fd(), SHUT_RDWR);
            try {
                // The v2 pack greeting adds an edit identity; the request/reply ABI is unchanged.
                // A pack from another first layer greets TFP14UP4: first layer, bound flag, edit identity
                // (u64 each); its replies carry one window ring per helper layer.
                std::array<uint8_t,32> hello{};
                size_t size = 8;
                const uint64_t first = first_layer(backend_);
                auto put = [&](uint64_t v) { for (unsigned i=0; i<8; ++i) hello[size+i]=uint8_t(v >> (8*i)); size += 8; };
                if (first != legacy_first) {
                    std::memcpy(hello.data(), "TFP14UP4", 8);
                    put(first); put(edit_id_ ? 1 : 0); put(edit_id_.value_or(0));
                } else {
                    std::memcpy(hello.data(), edit_id_ ? "TFP14UP3" : "TFP14UP2", 8);
                    if (edit_id_) put(*edit_id_);
                }
                if (transfer<true>(peer.get(), hello.data(), size)) serve(peer.get());
            } catch (...) {
                failed_.store(true);
                std::fputs("P14: backend failed; closing connection\n", stderr);
            }
            // EOF after a successful reply is also a retirement boundary.
            // Do not publish a partial batch or free a half still in flight.
            try { backend_.drain(); }
            catch (...) {
                failed_.store(true);
                std::fputs("P14: backend drain failed; disabling listener\n", stderr);
            }
            ::shutdown(peer.get(), SHUT_RDWR);
            break; // EOF, a protocol failure or shutdown retires all mappings.
        }
        ::shutdown(listener_.fd(), SHUT_RDWR);
        ended_.store(true, std::memory_order_release);
    }

public:
    // A listener bound to TCP port zero gets a kernel-assigned port.
    uint16_t tcp_port() const {
        sockaddr_in addr{};
        socklen_t len = sizeof(addr);
        if (::getsockname(listener_.fd(), reinterpret_cast<sockaddr*>(&addr), &len) < 0)
            detail::sys_error("P14 TCP port");
        return ntohs(addr.sin_port);
    }
    bool ended() const { return ended_.load(std::memory_order_acquire); }
    Server(Backend& backend, const char* endpoint, uint64_t max_tokens,
           std::optional<uint64_t> edit_id = std::nullopt)
        : backend_(backend), max_tokens_(max_tokens), edit_id_(edit_id) {
        if (max_tokens < batch_rows || max_tokens > (uint64_t{1} << 32))
            throw std::invalid_argument("P14: max_tokens must hold a batch and fit L14 cidx");
        wake_.set(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK));
        if (wake_.get() < 0) detail::sys_error("P14 eventfd");
        if (endpoint && !std::strncmp(endpoint, "tcp://", 6)) {
            const char* token = std::getenv("TF_DS_TAIL_TOKEN");
            if (!token || !*token) throw std::invalid_argument("P14 TCP needs TF_DS_TAIL_TOKEN");
            token_ = token;
            listener_.open_tcp(endpoint + 6);
        } else listener_.open(endpoint);
        worker_ = std::thread([this] { loop(); });
    }
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
    bool failed() const { return failed_.load(); }
    void join() { if (worker_.joinable()) worker_.join(); }
    void stop_and_join() {
        if (!worker_.joinable()) return;
        stop_.store(true);
        const uint64_t one = 1;
        while (::write(wake_.get(), &one, sizeof(one)) < 0 && errno == EINTR) {}
        worker_.join();
    }
    ~Server() { stop_and_join(); }
};
} // namespace p14