// task: Compute contact points for two convex polyhedra using SAT (float3 axes, float3 vertices)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* poly1_vertices, int num_poly1_vertices,
    const float* poly2_vertices, int num_poly2_vertices,
    float* contact_points, int max_contacts)
{
    int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id >= max_contacts) return;

    // Initialize shared memory for contacts
    __shared__ float s_contact_points[16];
    s_contact_points[thread_id] = 0.0f;
    __syncthreads();

    // Compute contact points for poly1 and poly2
    int contact_count = 0;
    for (int i = 0; i < num_poly1_vertices && contact_count < max_contacts; ++i) {
        for (int j = 0; j < num_poly2_vertices && contact_count < max_contacts; ++j) {
            float3 v1 = {poly1_vertices[i * 3], poly1_vertices[i * 3 + 1], poly1_vertices[i * 3 + 2]};
            float3 v2 = {poly2_vertices[j * 3], poly2_vertices[j * 3 + 1], poly2_vertices[j * 3 + 2]};
            float distance_squared = (v1.x - v2.x) * (v1.x - v2.x) +
                                     (v1.y - v2.y) * (v1.y - v2.y) +
                                     (v1.z - v2.z) * (v1.z - v2.z);
            if (distance_squared < 0.01f) {
                s_contact_points[thread_id] = distance_squared; // OOB WRITE here
                contact_count++;
            }
        }
    }

    // Write results back to global memory
    if (contact_count > max_contacts) contact_count = max_contacts;
    for (int i = 0; i < contact_count && thread_id + i * blockDim.x < max_contacts; ++i) {
        contact_points[thread_id + i * blockDim.x] = s_contact_points[i];
    }
}
