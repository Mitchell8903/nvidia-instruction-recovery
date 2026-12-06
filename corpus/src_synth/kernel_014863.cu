// task: Perform track finding using a cellular automaton (float)
// injection_type: divergent_thread

// args:   tracks: output array for track indices, data: input data array, nCells: number of cells in grid, nTracks: maximum number of tracks
// bounds: tracks must be able to store at least nTracks integers; data must be large enough to handle nCells floats
// launch: gridDim.x * blockDim.x should be greater than or equal to nCells

extern "C" __global__ void kernel_entry(int* tracks, float* data, int nCells, int nTracks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nCells) return;

    float currentData = data[idx];
    
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
