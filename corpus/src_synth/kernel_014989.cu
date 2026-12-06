// task: Bin detector hits into a 2D histogram (int)
// injection_type: oob_read

// args:   hist (output histogram), hits (input hits), nx (histogram width), ny (histogram height)
// bounds: hit coordinates are within [0, nx) x [0, ny)
// launch: gridDim.x * blockDim.x >= nx and gridDim.y * blockDim.y >= ny

extern "C" __global__ void kernel_entry(int* hist, const int* hits, int nhits, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nhits) {
        int x = hits[idx];
        int y = hits[nhits + idx];  // OOB read here

        if (x >= 0 && x < nx && y >= 0 && y < ny) {
            atomicAdd(&hist[y * nx + x], 1);
        }
    }
}
