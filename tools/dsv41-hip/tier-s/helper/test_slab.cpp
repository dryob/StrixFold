// Host-only: c++ -std=c++17 -Wall -Wextra -Werror test_slab.cpp -o test_slab && ./test_slab
#include "slab.h"
#include <cassert>

using namespace tier_s;

int main(){
    Slab slab{};
    assert(start_epoch(slab,100)==0);
    assert(acquire(&slab.magic)==magic && acquire(&slab.abi)==abi && acquire(&slab.epoch)==1);
    assert(acquire(&slab.heartbeat_ns)==100);

    // A stopped helper left sequence 7 outstanding and sequence 6's successful payload in place.
    slab.req_seq=7;
    slab.done_seq=6;
    slab.deadline_seq=7;
    slab.status=ok;
    slab.x[0]=123;
    slab.y[0]=42.0f;
    assert(start_epoch(slab,200)==7);
    assert(acquire(&slab.done_seq)==7);
    assert(acquire(&slab.status)==hip_failure && acquire(&slab.epoch)==2);
    assert(acquire(&slab.req_seq)==7 && acquire(&slab.heartbeat_ns)==200);
    assert(acquire(&slab.deadline_seq)==0 && slab.x[0]==123 && slab.y[0]==42.0f);

    // An idle restart leaves a genuinely completed reply alone.
    slab.req_seq=slab.done_seq=8;
    slab.status=ok;
    assert(start_epoch(slab,300)==8);
    assert(acquire(&slab.done_seq)==8 && acquire(&slab.status)==ok && acquire(&slab.epoch)==3);
}
