// task: FEM assembly for 3D tetrahedra using atomic updates (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to double array where results will be stored, 
//         nodes: pointer to node coordinates (4x3 double array), 
//         conn: pointer to connectivity table (Tetrahedron indices), 
//         weights: pointer to weights for the elements
// bounds: grid size matches number of tetrahedra, block size is 1 thread per element
// launch: (N,) for N tetrahedra

__device__ double compute_element_contribution(int* conn, double* nodes, int index) {
    int i = conn[index * 4 + 0];
    int j = conn[index * 4 + 1];
    int k = conn[index * 4 + 2];
    int l = conn[index * 4 + 3];

    double x_i = nodes[i * 3 + 0], y_i = nodes[i * 3 + 1], z_i = nodes[i * 3 + 2];
    double x_j = nodes[j * 3 + 0], y_j = nodes[j * 3 + 1], z_j = nodes[j * 3 + 2];
    double x_k = nodes[k * 3 + 0], y_k = nodes[k * 3 + 1], z_k = nodes[k * 3 + 2];
    double x_l = nodes[l * 3 + 0], y_l = nodes[l * 3 + 1], z_l = nodes[l * 3 + 2];

    // Example: compute a simple value for demonstration
    return (x_i * x_j + y_i * y_k + z_i * z_l) / ((x_i - x_j) * (y_i - y_k) * (z_i - z_l));
}

extern "C" __global__ void kernel_entry(double* data, double* nodes, int* conn, double* weights, int num_elements) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= num_elements) return;

    // Raw race: missing __syncthreads()
    double contribution = compute_element_contribution(conn, nodes, index);
    data[index] += contribution * weights[index];
}
