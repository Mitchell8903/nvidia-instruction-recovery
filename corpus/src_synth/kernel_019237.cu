// task: SGM path aggregation (float, diagonal BR->TL, P1/P2 from constant memory)
// injection_type: divergent_thread

// args:   gridDim.x = width, blockDim.x = height
// bounds: gridDim.x * blockDim.x <= 1024
// launch: one block per row

extern "C" __global__ void kernel_entry(float* P1, float* P2, const float* D, float* result) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= gridDim.x * blockDim.x) return;

    long long idx = x;
    float sum = 0.0f;

    for (; idx < 1024; idx += gridDim.x * blockDim.x) {
        if (threadIdx.x < 32) { __syncthreads(); } // Divergent barrier
        sum += P1[idx] * D[idx % 64] * P2[(x + (63 - idx % 64)) % 64];
    }

    atomicAdd(result + x, sum);
}
