// task: JFA initialization: mark site pixels with float coordinates and int ID.
// injection_type: safe

#include <cuda_runtime.h>

// args:   sites: array of float4 representing site pixels (x, y, z, id)
// bounds: sites is a 1D array of length num_sites
// launch: num_threads must be at least num_sites

__device__ void mark_site_pixels(float* sites, int num_sites) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    // Assuming the first 3 floats in each element are coordinates and the last is an ID
    float4 site = ((float4*)sites)[idx];
    float x = site.x;
    float y = site.y;
    float z = site.z;
    int id = __float2int_rn(site.w);

    // Mark the pixel with its ID (for simplicity, just store it back)
    ((float4*)sites)[idx] = make_float4(x, y, z, id);
}

extern "C" __global__ void kernel_entry(float* sites, int num_sites) {
    mark_site_pixels(sites, num_sites);
}
