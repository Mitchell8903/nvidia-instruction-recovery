// task: Simulate the propagation of seismic waves in a heterogeneous medium (float, acoustic wave equation FDM)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* u_in, float* u_out, float dx, float dt, int n_tsteps, int width, int height, int depth, int padding) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - padding;
    int j = blockIdx.y * blockDim.y + threadIdx.y - padding;
    int k = blockIdx.z * blockDim.z + threadIdx.z - padding;

    if (i >= 0 && i < width && j >= 0 && j < height && k >= 0 && k < depth) {
        float laplacian = 
            (-1.0f / dx / dx) * u_in[(k+1)*width*height + (j+1)*width + i] +
            (+2.0f / dx / dx) * u_in[k*width*height + j*width + i] +
            (-1.0f / dx / dx) * u_in[(k-1)*width*height + (j+1)*width + i] +
            (-1.0f / dx / dx) * u_in[(k+1)*width*height + (j-1)*width + i] +
            (+2.0f / dx / dx) * u_in[k*width*height + (j-1)*width + i] +
            (-1.0f / dx / dx) * u_in[(k-1)*width*height + (j+1)*width + i];

        // Out-of-bounds read
        u_out[k*width*height + j*width + i] = u_in[(k+1)*width*height + (j+1)*width + i + 1]; // Shifted by +1

    }

    __syncthreads();
}
