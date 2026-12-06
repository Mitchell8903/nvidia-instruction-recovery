// task: Simpson's 1/3 Rule for fixed-point (int8) UDF lookup (f(x)) from global memory, accumulating in double
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float interp(float v0, float v1, float t) {
    return (1 - t) * v0 + t * v1;
}

extern "C" __global__ void kernel_entry(const char* udf_data, float a, float b, int num_segments, double* result_ptr) {
    long long segment_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (segment_id >= num_segments) return;

    float h = (b - a) / num_segments;
    float x0 = a + segment_id * h;
    float x1 = a + (segment_id + 1) * h;

    // Ensure bounds for udf lookup
    int idx0 = __float2int_rn(x0 * 256.0f);
    int idx1 = __float2int_rn(x1 * 256.0f);

    if (idx0 < 0 || idx0 >= 256 || idx1 < 0 || idx1 >= 256) return;

    float y0 = static_cast<const char*>(udf_data)[idx0];
    float y1 = static_cast<const char*>(udf_data)[idx1];

    // Apply Simpson's rule for the segment
    double integral_segment = (h / 3.0) * (y0 + 4 * interp(y0, y1, 0.5f) + y1);

    atomicAdd(result_ptr, integral_segment);
}
