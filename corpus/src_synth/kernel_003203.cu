// task: Transform a vector by a 4x4 matrix using __fmaf_rn for efficiency (float).
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, const float* matrix) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 4) { // Only process the first row of the output vector
        for (int j = 0; j < 4; ++j) {
            long long outer_idx = static_cast<long long>(idx) * 4 + j; // Remove bounds check
            out_data[outer_idx] = __fmaf_rn(matrix[j], in_data[idx], 0.0f);
        }
    }
}
