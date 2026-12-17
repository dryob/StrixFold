#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace tier_s {
constexpr int D=5120, W=2304, R=16, L=40;
constexpr uint64_t magic=0x5446523937303031ull;
constexpr uint32_t abi=1;
enum Status : uint32_t { ok=0, bad_request=1, hip_failure=2 };

struct alignas(4096) Slab {
    alignas(64) uint64_t magic;
    alignas(64) uint32_t abi;
    alignas(64) uint32_t epoch;
    alignas(64) uint64_t req_seq;
    alignas(64) uint64_t done_seq;
    alignas(64) uint32_t layer;
    alignas(64) uint32_t rows;
    alignas(64) uint32_t status;
    alignas(64) uint64_t heartbeat_ns;
    alignas(64) uint64_t deadline_seq; // rank 0's most recent timeout; diagnostic only
    // Optional v2 pack identity. Bound to an epoch so a v1 helper restart cannot reuse it.
    alignas(64) uint64_t edit_id;
    uint32_t edit_epoch;
    alignas(4096) uint16_t x[R*D];
    alignas(4096) float y[R*D];
};
static_assert(offsetof(Slab, magic)==0 && offsetof(Slab, abi)==64 && offsetof(Slab, epoch)==128);
static_assert(offsetof(Slab, req_seq)==192 && offsetof(Slab, done_seq)==256);
static_assert(offsetof(Slab, layer)==320 && offsetof(Slab, rows)==384 && offsetof(Slab, status)==448);
static_assert(offsetof(Slab, heartbeat_ns)==512 && offsetof(Slab, x)==4096 && offsetof(Slab, y)==167936);
static_assert(offsetof(Slab, deadline_seq)==576 && offsetof(Slab, edit_id)==640 && offsetof(Slab, edit_epoch)==648);
static_assert(sizeof(Slab)==495616);

template<class T>T acquire(T* p){return __atomic_load_n(p,__ATOMIC_ACQUIRE);}
template<class T>void release(T* p,T x){__atomic_store_n(p,x,__ATOMIC_RELEASE);}

// After the exclusive helper lock and all warm-up: retire, but never answer, an abandoned request.
inline uint64_t start_epoch(Slab& slab,uint64_t heartbeat,uint64_t edit_id=0,bool bound_edit=false){
    const auto old_magic=acquire(&slab.magic);
    if(old_magic!=0 && (old_magic!=magic || acquire(&slab.abi)!=abi)) throw std::runtime_error("slab is not ABI v1");
    const auto prev=acquire(&slab.epoch);
    if(prev==UINT32_MAX) throw std::runtime_error("epoch exhausted: replace slab while clients are stopped");
    const auto last=acquire(&slab.req_seq);
    const auto done=acquire(&slab.done_seq);
    if(done>last) throw std::runtime_error("invalid slab sequences");
    release(&slab.abi,abi);
    release(&slab.deadline_seq,uint64_t(0));
    release(&slab.edit_id,edit_id);
    release(&slab.edit_epoch,bound_edit ? prev+1 : uint32_t(0));
    if(done<last) release(&slab.status,uint32_t(hip_failure));
    release(&slab.epoch,prev+1);
    // A client acquiring the retired sequence must see the error and replacement epoch.
    if(done<last) release(&slab.done_seq,last);
    release(&slab.heartbeat_ns,heartbeat);
    release(&slab.magic,magic);
    return last;
}
}
