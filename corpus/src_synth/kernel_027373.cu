// task: Perform 8x8 Intra-prediction using Horizontal_Up mode (float, H.264-like)
// injection_type: oob_write

// args:   pred_out: output prediction buffer of size 8x8
// bounds: width and height are at least 9 to avoid out-of-bounds access
// launch: gridDim.x * blockDim.x = 64, gridDim.y * blockDim.y = 1

__device__ float getPrediction(float* pred_in, int x, int y) {
    if (x < 0 || y < 0 || x >= 8 || y >= 8) return 0.0f;
    return pred_in[y * 9 + x];
}

extern "C" __global__ void kernel_entry(float* pred_out, float* pred_in) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= 8) return;

    float prev = getPrediction(pred_in, x - 1, threadIdx.y);
    pred_out[threadIdx.y * 8 + x] = prev; // Out-of-bounds write: x can be 0
}
