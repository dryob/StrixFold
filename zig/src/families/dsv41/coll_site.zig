//! Wire-level diagnostic sites without the GPU collective implementation.
/// Where in the forward a collective is issued: every all-gather the family makes, by pass. The decode rounds' and the
/// drafter's are the gathers among round.Point / draft.Point; `layer` is the layer (the drafter's block, the Markov
/// step; the head's is the layer count).
pub const Phase = enum(u16) {
    round_engram = 1, // round.zig stretch: Point.engram_gather
    round_attn, // Point.attn_gather
    round_moe, // Point.moe_gather
    round_head, // Point.head_gather
    prompt_engram, // prompt.zig engramApply (a prompt chunk)
    prompt_attn, // prompt.gather after attention
    prompt_moe, // prompt.gather after the MoE
    prompt_head, // prompt.head
    draft_attn, // draft.zig body: draft.Point.attn_gather
    draft_moe, // draft.Point.moe_gather
    draft_markov, // the Markov steps' bests (layer: the step)
    ring_setup, // CUDA: the RDMA rings' queue-pair infos and their start barrier
    two_parts, // CUDA world 4: prompt2d's parts
    two_pair, // CUDA world 4: prompt2d's pair exchanges
    test_only = 0xffff,
};

pub const Site = struct {
    phase: Phase,
    layer: u16,

    pub fn at(phase: Phase, layer: usize) Site {
        return .{ .phase = phase, .layer = @intCast(layer) };
    }
};
