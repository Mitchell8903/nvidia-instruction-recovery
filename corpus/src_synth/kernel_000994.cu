// task: Reverse spatial dimensions (H and W) for 2D tensor, float32.
// injection_type: waw_data_race

// args:   input - input tensor of shape [N, C, H, W], output - output tensor of shape [N, C, W, H]
// bounds: N > 0, C > 0, H > 0, W > 0
// launch: (N * C * H * W) / (blockSize.x * blockSize.y * blockDim.z)

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C * H * W) {
        const int n = idx / (C * H * W);
        const int c = (idx / (H * W)) % C;
        const int h = (idx / W) % H;
        const int w = idx % W;

        // Injected WAW data race
        output[n * C * W * H + c * W * H + w * H + h] = 1.0f;  // Plain non-atomic write instead of atomicAdd/Exch/CAS
    }
}
