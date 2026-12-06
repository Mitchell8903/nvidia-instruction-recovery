// task: Float 1D Cubic Interpolation (Catmull-Rom)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input array of float values
// bounds: data has at least size n+3 where n is the number of interpolation points
// launch: grid-size: (n/1024 + 1), block-size: 1024

__device__ float cubic_interpolate(float a, float b, float c, float d, float t) {
    const float tt = t * t;
    const float ttt = tt * t;
    return (
        -a / 6.0f * ttt + 
         b / 2.0f * ttt - 
         c / 2.0f * tt + 
          d / 6.0f * tt +
        (3.0f * a - 5.0f * b + 2.0f * c) * t -
        (a - 3.0f * b + 3.0f * c - d)
    );
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change to out-of-bounds write
        float t = static_cast<float>(idx);
        float a = data[max(0, idx - 2)];
        float b = data[idx];
        float c = data[min(n - 1, idx + 2)];
        float d = data[min(n - 1, idx + 3)];
        float result = cubic_interpolate(a, b, c, d, t);
        data[idx] = result;
    }
}
