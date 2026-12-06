// task: Calculate N transformation matrices for camera-to-robot calibration (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N - number of transformations
// bounds: N > 0, N <= max number of blocks * threads per block
// launch: N / blockDim.x + (N % blockDim.x != 0)
extern "C" __global__ void kernel_entry(float* output, const float* input, int N) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    long long index = static_cast<long long>(bid * blockDim.x) + tid;

    if (index < N) {
        // Example transformation: identity matrix
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                output[index * 16 + i * 4 + j] = (i == j) ? 1.0f : 0.0f;
            }
        }
    }
}
