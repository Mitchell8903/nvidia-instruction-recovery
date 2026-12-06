// task: SGM path aggregation (float, diagonal TL->BR, P1/P2 from constant memory)
// injection_type: safe

// args:   in: input array of floats, out: output array of floats, diagTLBR: diagonal top-left to bottom-right, p1: pointer to first element of p1 array, p2: pointer to first element of p2 array
// bounds: grid and block sizes must be 1x1, input size must be at least 1 element, p1 and p2 arrays must have at least 1 element each
// launch: gridsize=blocksize=1; in/out/p1/p2 sizes match

extern "C" __global__ void kernel_entry(float* in, float* out, const float* diagTLBR, const float* p1, const float* p2) {
    const int idx = threadIdx.x;
    if (idx >= 0 && idx < blockDim.x * gridDim.x) {
        const float val_in = in[idx];
        const float val_p1 = p1[idx];
        const float val_p2 = p2[idx];
        const float diag_val = diagTLBR[0];

        out[idx] = val_in + diag_val * (val_p1 - val_p2);
    }
}
