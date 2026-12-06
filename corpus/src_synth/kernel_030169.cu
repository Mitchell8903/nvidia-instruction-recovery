// task: Batch process multiple 3D face flips concurrently with collision detection (float)
// injection_type: waw_data_race

// args:   faces: input 3D face data, flips: flip directions, num_faces: number of faces
// bounds: num_faces > 0
// launch: grid stride loop over faces

extern "C" __global__ void kernel_entry(float* faces, int* flips, int num_faces) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_faces) {
        float* face = &faces[idx * 9]; // Each face has 9 vertices
        int flip = flips[idx];
        
        // Bounds check for flip direction
        if (flip != -1 && flip != 1) {
            return; // Invalid flip direction, skip processing
        }
        
        // Perform the face flip
        for (int i = 0; i < 9; ++i) {
            int new_idx = (i + flip * (4 - (i % 3))) % 9;
            float temp = face[i];
            if (threadIdx.x == 0) { // Remove this guard to cause WAW race
                face[i] = face[new_idx]; // Plain non-atomic write
                face[new_idx] = temp;   // Plain non-atomic write
            }
        }
    }
}
