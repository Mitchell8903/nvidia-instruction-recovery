// task: Update periodic boundary conditions for atom images (float3).
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float3* images, float3 boxSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (; idx <= blockDim.x * gridDim.x; idx += stride) { // Change '<' to '<='
        float3& atom = images[idx];

        if (atom.x < 0.0f) atom.x += boxSize.x;
        else if (atom.x >= boxSize.x) atom.x -= boxSize.x;

        if (atom.y < 0.0f) atom.y += boxSize.y;
        else if (atom.y >= boxSize.y) atom.y -= boxSize.y;

        if (atom.z < 0.0f) atom.z += boxSize.z;
        else if (atom.z >= boxSize.z) atom.z -= boxSize.z;
    }
}
