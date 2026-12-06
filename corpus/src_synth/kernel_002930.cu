// task: Generate uniform samples within a 3D unit cube (float3 seed, float3 output_sample).
// injection_type: safe

// args:   seed - input random seed for sample generation
// bounds: none
// launch: block size must be at least (1,1,1)
extern "C" __global__ void kernel_entry(float3 *seed, float3 *output_sample) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Generate uniform random samples in [0, 1)
    float r1 = seed[idx].x;
    float r2 = seed[idx].y;
    float r3 = seed[idx].z;

    // Transform to the unit cube
    output_sample[idx] = make_float3(r1, r2, r3);
}
