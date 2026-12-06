// task: JFA finalization: calculate true half Euclidean distance from JFA output.
// injection_type: safe

#include <cuda_runtime.h>

// args:   jfa_out: pointer to the JFA output array [float]
// bounds: jfa_out is a 1D array of length N, where N is positive
// launch: grid stride loop over jfa_out

extern "C" __global__ void kernel_entry(float* jfa_out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float distance = 0.0f;
    for (int i = 0; i < 3; ++i) {
        float diff = jfa_out[idx * 3 + i] - jfa_out[N + idx * 3 + i];
        distance += diff * diff;
    }

    jfa_out[2 * N + idx] = __fsqrt_rn(distance);
}
