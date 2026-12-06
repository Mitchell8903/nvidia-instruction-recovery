// task: Compute grid cell coordinates in 2D for `float` positions (float2 to int2)
// injection_type: waw_data_race

// args:   pos: float2 positions
// bounds: none
// launch: Nx1, N is number of positions

extern "C" __global__ void kernel_entry(float2* pos, int2* cell, const int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float x = pos[idx].x;
        float y = pos[idx].y;
        
        // Compute grid cell coordinates
        int2 c = make_int2(
            static_cast<int>(floorf(x)),
            static_cast<int>(floorf(y))
        );
        
        // Bounds check for the cell coordinates (removed)
        cell[idx] = c;  // WAW data race: multiple threads can write to the same address in `cell`
    }
}
