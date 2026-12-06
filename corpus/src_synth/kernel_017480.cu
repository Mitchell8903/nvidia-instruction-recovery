// task: Filter N joint angle streams using a low-pass filter (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   angles[] - input joint angles [N]
//         weights[] - filter weights [3]
//         filtered_angles[] - output filtered joint angles [N]
// bounds: N > 0, weights[0] + weights[1] + weights[2] == 1.0
// launch: grid-stride loop, dynamic shared memory not allowed

extern "C" __global__ void kernel_entry(float* angles, float* weights, float* filtered_angles, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            long long offset = idx + i + 1; // Shift read index by +1
            if (offset >= 0 && offset < N) { // Bounds check remains unchanged
                sum += angles[offset] * weights[i + 1];
            }
        }
        filtered_angles[idx] = sum;
    }
}
