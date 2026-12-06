// task: Bisection method for float, with a global atomic counter for root discoveries
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* a, float* b, int n, int* counter) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float fa = a[idx];
    float fb = b[idx + 1]; // Injected oob_read: shift index by +1

    if (fa * fb > 0.0f) return; // No sign change, not a root

    while ((fb - fa) / (b[idx] - a[idx]) > 1e-7f && fa != fb) {
        float mid = (fa + fb) / 2.0f;
        float fm = mid;

        if (fm * fa < 0.0f) {
            fb = fm;
        } else {
            fa = fm;
        }
    }

    atomicAdd(counter, 1);
}
