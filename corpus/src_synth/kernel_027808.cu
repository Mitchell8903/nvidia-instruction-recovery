// task: Multi-reference frame prediction (average of N frames, uint8)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   frames: pointer to an array of N input frames, each of size WxH
// bounds: N > 0, W > 0, H > 0
// launch: (N * W * H) / blockDim.x threads

extern "C" __global__ void kernel_entry(const unsigned char* frames, unsigned char* output, int N, int W, int H) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N * W * H)) return;

    long long frame_idx = idx / (W * H);
    long long pixel_idx = idx % (W * H);

    unsigned int sum = 0;
    for (int i = 0; i < N; ++i) {
        sum += frames[pixel_idx + i * W * H];
    }

    output[idx] = static_cast<unsigned char>(sum / N); // Removed __syncthreads()
}
