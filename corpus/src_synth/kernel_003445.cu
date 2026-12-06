// task: Compute primitive bounding boxes for BVH construction (float3, global memory)
// injection_type: oob_read

// args:   input_points - pointer to array of float3 points, num_points - number of points, output_bounds - pointer to array of float4 bounds
// bounds: num_points > 0, input_points and output_bounds are valid pointers for the given size
// launch: grid-stride loop, block size (1, 1, 1), threads per point

extern "C" __global__ void kernel_entry(float3* input_points, int num_points, float4* output_bounds) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_points) {
        return;
    }

    const float3& point = input_points[idx];
    float4& bound = output_bounds[idx];

    bound.x = point.x;
    bound.y = point.y;
    bound.z = point.z;
    bound.w = 0.0f;

    __syncthreads();

    for (int i = 1; i <= num_points; ++i) { // Modify the loop upper-bound to be one past the end
        long long other_idx = blockIdx.x * blockDim.x + threadIdx.x + i;
        
        if (other_idx >= num_points) {
            continue;
        }

        const float3& other_point = input_points[other_idx];

        bound.x = min(bound.x, other_point.x);
        bound.y = min(bound.y, other_point.y);
        bound.z = min(bound.z, other_point.z);

        __syncthreads();
    }
}
