// task: Compute inverse of a 3x3 matrix (float).
// injection_type: raw_data_race

// args:   mat: input 3x3 matrix to invert
// bounds: none
// launch: grid-stride loop; block size <= 1

extern "C" __global__ void kernel_entry(float* mat) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 9) return;

    float m[3][3] = {
        {mat[idx], mat[idx+3], mat[idx+6]},
        {mat[idx+1], mat[idx+4], mat[idx+7]},
        {mat[idx+2], mat[idx+5], mat[idx+8]}
    };

    __syncthreads(); // Missing barrier here

    float det = m[0][0] * (m[1][1]*m[2][2] - m[1][2]*m[2][1]) -
                 m[0][1] * (m[1][0]*m[2][2] - m[1][2]*m[2][0]) +
                 m[0][2] * (m[1][0]*m[2][1] - m[1][1]*m[2][0]);

    if (det == 0.0f) {
        mat[idx] = 0.0f;
        mat[idx+3] = 0.0f;
        mat[idx+6] = 0.0f;
        mat[idx+1] = 0.0f;
        mat[idx+4] = 0.0f;
        mat[idx+7] = 0.0f;
        mat[idx+2] = 0.0f;
        mat[idx+5] = 0.0f;
        mat[idx+8] = 0.0f;
    } else {
        float inv_det = 1.0f / det;
        mat[idx] = (m[1][1]*m[2][2] - m[1][2]*m[2][1]) * inv_det;
        mat[idx+3] = -(m[1][0]*m[2][2] - m[1][2]*m[2][0]) * inv_det;
        mat[idx+6] = (m[1][0]*m[2][1] - m[1][1]*m[2][0]) * inv_det;
        mat[idx+1] = -(m[0][1]*m[2][2] - m[0][2]*m[2][1]) * inv_det;
        mat[idx+4] = (m[0][0]*m[2][2] - m[0][2]*m[2][0]) * inv_det;
        mat[idx+7] = -(m[0][0]*m[2][1] - m[0][1]*m[2][0]) * inv_det;
        mat[idx+2] = (m[0][1]*m[1][2] - m[0][2]*m[1][1]) * inv_det;
        mat[idx+5] = -(m[0][0]*m[1][2] - m[0][2]*m[1][0]) * inv_det;
        mat[idx+8] = (m[0][0]*m[1][1] - m[0][1]*m[1][0]) * inv_det;
    }
}
