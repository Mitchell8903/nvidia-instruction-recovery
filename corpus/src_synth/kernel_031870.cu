// task: Initialize vehicle attributes from constant memory (float)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(const float* attrs, float* out, int num_attrs) {
    const long long attr_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (attr_idx < num_attrs) {
        // Race condition here: read from global memory before write to global memory
        out[attr_idx] = attrs[attr_idx];  // This line causes the race
        __syncthreads();
    }
}
