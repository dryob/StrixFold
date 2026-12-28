#pragma once

namespace p14 {
// The staged pack interleaves w1/w3/w2 for each expert. Keep the first half
// of shard 1's trellises in pinned RAM, in one contiguous range per layer.
// The five pointer tables alias one device slot. Only the current layer's
// shard 1 reads it, after attention and shard 0 have run.
struct StreamedExperts {
    struct Span {
        uint64_t begin=0, end=0;
        uint8_t* host=nullptr;
        uint64_t size() const { return end-begin; }
    };
    std::array<Span,max_layers> spans{};
    Address slot=0;
    hipStream_t transfer{};
    hipEvent_t available{}, loaded{};

    // Items still contain absolute file offsets here. Require staged order and
    // disjoint records so no resident tensor can alias a streamed range.
    template<class Items,class Directory>
    void plan(const Items& items,const Directory& directory) {
        uint64_t end=0;
        for(const auto& r:directory) {
            check(r.offset>=end,"streaming requires ordered, disjoint pack records");
            end=r.offset+r.size;
        }
        for(int i=0;i<max_layers;i++) {
            auto& span=spans[i];
            const string stem=to_string(min_first+i)+".ranks.1.experts.";
            span.begin=span.end=items.at(stem+"w1.tr.0").addr;
            for(int e=0;e<experts/2;e++) for(auto proj:{"w1","w3","w2"}) {
                const auto& p=items.at(stem+proj+".tr."+to_string(e));
                check(p.addr==span.end,"streaming requires contiguous expert trellises");
                span.end+=p.size;
            }
            check(!i || spans[i-1].end<=span.begin,"streaming requires layer order");
        }
    }

    template<class Items,class Upload>
    void load(Resources& mem,Items& items,uint64_t data,uint64_t length,Upload upload) {
        uint64_t pinned=0,capacity=0;
        for(auto& s:spans) {
            s.host=mem.pinned(s.size());
            pinned+=s.size();
            capacity=std::max(capacity,s.size());
        }
        slot=mem.alloc(capacity);
        const Address weights=mem.alloc(length-data-pinned);
        auto address=[&](uint64_t offset) {
            uint64_t skipped=data;
            for(const auto& s:spans) {
                if(offset<s.begin) break;
                if(offset<s.end) return slot+(offset-s.begin);
                skipped+=s.size();
            }
            return weights+(offset-skipped);
        };
        for(auto& [name,p]:items) p.addr=address(p.addr);
        Address dst=weights;
        uint64_t offset=data;
        for(const auto& s:spans) {
            upload(s.begin,dst,nullptr);
            dst+=s.begin-offset;
            upload(s.end,0,s.host);
            offset=s.end;
        }
        upload(length,dst,nullptr);
        if(mem.copy) {
            HIP(hipStreamCreateWithFlags(&transfer,hipStreamNonBlocking));
            HIP(hipEventCreateWithFlags(&available,hipEventDefault));
            HIP(hipEventCreateWithFlags(&loaded,hipEventDefault));
        }
        std::fprintf(stderr,"P14 streamed experts pinned=%llu slot=%llu saved=%llu\n",
            (unsigned long long)pinned,(unsigned long long)capacity,(unsigned long long)(pinned-capacity));
    }

    // Pair each refill with the preceding layer's last use, including the
    // wrap from L19 to L15 between halves. Keep B's input FIFO independent.
    void prefetch(hipStream_t compute,int i) {
        if(!slot) return;
        const auto& s=spans[i];
        if(transfer) {
            HIP(hipEventRecord(available,compute));
            HIP(hipStreamWaitEvent(transfer,available,0));
        }
        HIP(hipMemcpyAsync(ptr(slot),s.host,s.size(),hipMemcpyHostToDevice,transfer?transfer:compute));
        if(transfer) HIP(hipEventRecord(loaded,transfer));
    }
    void wait(hipStream_t compute) {
        if(transfer) HIP(hipStreamWaitEvent(compute,loaded,0));
    }
    ~StreamedExperts() {
        if(transfer) hipStreamSynchronize(transfer);
        if(available) hipEventDestroy(available);
        if(loaded) hipEventDestroy(loaded);
        if(transfer) hipStreamDestroy(transfer);
    }
};
} // namespace p14
