// task: Copy ray hit data (position, normal, material_id) to output buffer (float4, int).
// injection_type: divergent_thread

// args:   input_data: pointer to input ray hit data (position, normal, material_id), output_data: pointer to output buffer (float4, int)
// bounds: input_data is at least num_hits * 3 floats and output_data is at least num_hits * 5 ints
// launch: gridDim.x * blockDim.x must be >= num_hits

extern "C" __global__ void kernel_entry(float* input_data, int* output_data, int num_hits) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(num_hits)) {
        float4 position = {input_data[index * 3], input_data[index * 3 + 1], input_data[index * 3 + 2], 0.0f};
        int material_id = input_data[index * 3 + 3];
        if (threadIdx.x < num_hits) {
            __syncthreads();
        }
        output_data[index * 5] = __float_as_int(position.x);
        output_data[index * 5 + 1] = __float_as_int(position.y);
        output_data[index * 5 + 2] = __float_as_int(position.z);
        output_data[index * 5 + 3] = 0;
        output_data[index * 5 + 4] = material_id;
    }
}
