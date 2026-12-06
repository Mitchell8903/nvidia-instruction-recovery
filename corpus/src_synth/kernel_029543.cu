// task: Identify mesh areas with high geometric detail (float)
// injection_type: safe

// args:   float *mesh_areas: pointer to array of mesh areas
// bounds: mesh_areas is a valid pointer; size of mesh_areas is known at compile time
// launch: grid size must be equal to block size, each thread processes one area

extern "C" __global__ void kernel_entry(float *mesh_areas) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= sizeof(mesh_areas) / sizeof(float)) return;

    float area = mesh_areas[index];
    if (area > 0.1f) {
        // High detail area
        mesh_areas[index] *= 2.0f; // Example operation to emphasize high detail
    }
}
