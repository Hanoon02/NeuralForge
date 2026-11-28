import math
# Eigenvalues, eigenvectors, and SVD: foundations of PCA, spectral methods, and matrix factorizations.
'''
Fundamentals:

1. Eigenvector, is a vector whose direction does not change when a matrix transformation is applied to it.
2. Eigenvalue, is a scalar that scales the eigenvector.
'''


'''
How to compute eigenvalue of a matrix?
1. The characteristic equation is det(A-λI) = 0
2. Solving this gives you two values of λ, which are the eigenvalues of the matrix.

Being code, and in python, there is no step that solves the determinant symbolically.
'''

def eigenvalues_2x2(A):
    
    # Unpacking the values for simplicity
    a, b = A[0]
    c, d = A[1]
    
    # Solving for det(A-λI) = 0 is same as solving for det(A) = λ^2 - (a+d)λ + (ad-bc) = 0
    # Plugging this into the quadratic formula, we get:
    # λ = (a+d) ± sqrt((a+d)^2 - 4(ad-bc)) / 2
    # Now a+d is and will be called as trace and ad-bc will be called as determinant
    # Lets define discriminant as (a+d)^2 - 4(ad-bc), which becomes trace^2 - 4*determinant
    # Finally the solution becomes:
    # λ = trace ± sqrt(discriminant) / 2, splitting it, gives us two solutions,
    # λ1 = trace + sqrt(discriminant)) / 2
    # λ2 = trace - sqrt(discriminant)) / 2
    
    
    trace = a + d
    determinant = a*d - b*c
    discriminant = trace**2 - 4*determinant
    lambda1 = (trace + math.sqrt(discriminant)) / 2
    lambda2 = (trace - math.sqrt(discriminant)) / 2
    return lambda1, lambda2
    
    


'''
To get eigenvectors, its not the same having a finite set of results, as was in case of eigenvalues.

1. For each eigenvalue, solve the system of linear equations (A-λI)v = 0
2. v for a 2x2 is [x, y]
3. When solving this, we always take Y=1 and then compute the X value, which is x = -b/a or x = -d/c
4. Finally, we get the eigenvector as [X, 1]
5. There is an eigenvector of that type for all equations.

Consider this as a base set of eigenvalues, thats it.

There has to be specific handling for division by zero issue, we can either use the non zero equation result, or use [1, 0] as a fallback.

'''

def eigenvector(A, eigenvalues):
    a, b = A[0]
    c, d = A[1]
    
    eigenvectors = []
    for eigenvalue in eigenvalues:
        temp_a = a - eigenvalue
        temp_d = d - eigenvalue
        temp_b, temp_c = b, c
        y_1 = 1
        y_2 = 1

        
        if temp_a != 0 and temp_c != 0:
            x_1 = - temp_b / temp_a
            x_2 = - temp_d / temp_c
            eigenvectors.extend([[x_1, y_1], [x_2, y_2]])
        elif temp_a != 0:
            x_1 = -temp_b / temp_a
            eigenvectors.append([x_1, y_1])
        elif temp_c != 0:
            x_2 = -temp_d / temp_c
            eigenvectors.append([x_2, y_2])
        else:
            eigenvectors.append([1, 0])
        
    return eigenvectors



'''
QR Decomposition:
We can represent any square matrix as a product of an orthogonal matrix and an upper triangular matrix.

ie, A = Q * R, where Q is orthogonal and R is upper triangular.

'''

def dot_product(vector_a, vector_b): # Used repetitively for QR decomposition
    return sum(a * b for a, b in zip(vector_a, vector_b))
def vector_norm(vector): # Used repetitively for QR decomposition
    return math.sqrt(dot_product(vector, vector))

def qr_decomposition(A):
    row_count = len(A)
    column_count = len(A[0])
    
    orthonormal_vectors = [] # The matrix formed from this will be the Q matrix
    
    # Orthonormal vectors are computed using Gram-Schmidt process
    # Its done column by column
    # Actual method involves creating orthonormal for first column
    # Then subtracting its projection from the second column and normalizing the result
    # This process is repeated for each column
    # Finally, the orthonormal vectors are normalized to form the Q matrix
    
    # In reality, this can be compressed to a single formula, which is:
    # u_j = v_j - sum(dot_product(u_i, v_j) * u_i for i in range(j))
    # Where u_j is the orthonormal vector and v_j is the original vector
    
    for column_index in range(column_count):
        original_column = [A[row_index][column_index] for row_index in range(row_count)]
        orthonormal_column = original_column.copy()
        
        for previous_orthonormal_vector in orthonormal_vectors: # Running the summarized equation
            projection_coefficient = dot_product(previous_orthonormal_vector, original_column)
            orthonormal_column = [orthonormal_column[i] - projection_coefficient * previous_orthonormal_vector[i] for i in range(row_count)]
            
        orthogonal_normalized_column = vector_norm(orthonormal_column)
        orthonormal_vector = [column / orthogonal_normalized_column for column in orthonormal_column] # Normalizing the result
        orthonormal_vectors.append(orthonormal_vector) # Adding the result to the list
        
    Q_matrix = [
        [orthonormal_vectors[column_index][row_index] for column_index in range(column_count)]
        for row_index in range(row_count)
    ]
    
    R_matrix = [[0.0] * column_count for _ in range(column_count)] # The matrix will be the upper triangular matrix, with correct values updated

    # Mathematically, R_matrix = Q_matrix(transpose) * A
    # But each entry of R_matrix, ie r_ij = dot_product(Q_matrix[i], A[i])
    
    for i in range(column_count):
        for j in range(column_count):
            q_vector = [Q_matrix[row_index][i] for row_index in range(row_count)]
            a_vector = [A[row_index][j] for row_index in range(row_count)]
            R_matrix[i][j] = dot_product(q_vector, a_vector)
 
    
    return Q_matrix, R_matrix
    
    
'''
Eigen Value Decomposition:

We can represent a square matrix into three simple matrices: A = P * D * P^-1, composing of it's eigenvalues and eigenvectors.
It helps in simplifying the matrix operation and understand the behaviour of linear transformation.

P^-1 - Expresses the input in eigenvector coordinate system
D - Scales each eigenvector direction by its eigenvalue
P - Transforms back to the original coordinate system

This can be useful for expensive matrix operation, like exponentiation etc.

The below implementation is simplified for 2x2 matrix, but can be extended to any size.
'''

def inverse(A):
    a, b = A[0]
    c, d = A[1]

    determinant = a * d - b * c
    if determinant == 0:
        raise ValueError("Matrix is singular and has no inverse")
    return [
        [d / determinant, -b / determinant],
        [-c / determinant, a / determinant],
    ]

def eigen_decomposition(A):
    eigenvalues = eigenvalues_2x2(A)
    eigenvectors = eigenvector(A, eigenvalues)
    P = [
        [eigenvectors[column][row] for column in range(2)]
        for row in range(2)
    ]
    D = [
        [eigenvalues[0], 0.0],
        [0.0, eigenvalues[1]],
    ]
    P_inverse = inverse(P)
    return P, D, P_inverse


'''
Singular Value Decomposition:

Following the footsteps of eigenvalue decomposition, we can represent a matrix into three simple matrices: A = U * S * V_transpose, composing of it's singular values and singular vectors.

The matrices defined here are going to follow certain strict properies, and those assumptions are needed to create a means to derive them too.

V_transpose - Rotation of the matrix in the input space
1. Its an orthogonal matrix.
2. Columns are called as right singular vectors.
3. The vectors describe the direction in the input space along which transformation operations, such a rotation or reflection of the matrix

S - Scaling matrix
1. Its a diagonal matrix containing singular values.
2. These are non negative in nature and each value represents the magnitude of the transformation along the corresponding singular vector.
3. The values follow the property of: σ_1 >= σ_2 >= ... >= σ_n >= 0

U - Rotation of the matrix in the output space
1. Its an orthogonal matrix.
2. Columns are called as left singular vectors.
3. Determines how the resulting directions are oriented in the output space.

Deriving these matrices can be done simply by mapping the process to Eigenvalue Decomposition.

First, A = A = U * S * V_transpose
Taking the transpose and multiplying both sides by A, we get:
A_transpose * A = V * S_transpose * U_transpose * U * S * V_transpose

Since U is orthogonal, U_transpose * U = I, the identity matrix.
A_transpose * A = V * S_transpose * S * V_transpose

Since S is a diagonal matrix, S_transpose * S = S^2
A_transpose * A = V * S^2 * V_transpose, here V is orthogonal, so inverse is same as transpose.
thus we finally end up with A_transpose * A = V * S^2 * V_transpose

This is similar to Eigenvalue Decomposition, where A = P * D * P_inverse

Thus, the first part to get solved is S = diagonal matrix of root of eigenvalues of A_transpose * A
and second part, V = eigenvectors of A_transpose * A

With 2 out of 3 variables solved for, the third part U can be obtained by solving A = U * S * V_transpose
Upon rearranging, we get: U = A * V * S^-1
'''

def transpose(A):
    return [
        [A[row][column] for row in range(len(A))]
        for column in range(len(A[0]))
    ]

def multiply(A, B):
    return [
        [
            sum(A[row][index] * B[index][column] for index in range(len(B)))
            for column in range(len(B[0]))
        ]
        for row in range(len(A))
    ]

def singular_value_decomposition(A):
    # Gram matrix is the standard name for A_transpose * A, since each entry is dot product of two columns of A
    gram = multiply(transpose(A), A)
    eigenvalues = eigenvalues_2x2(gram)
    eigenvectors = eigenvector(gram, eigenvalues)

    # Normalizing the eigenvectors to make them orthonormal.
    columns = []
    for vector in (eigenvectors[0], eigenvectors[1]):
        length = vector_norm(vector)
        columns.append([value / length for value in vector])

    V = [
        [columns[column][row] for column in range(2)]
        for row in range(2)
    ]
    S = [
        [math.sqrt(eigenvalues[0]), 0.0],
        [0.0, math.sqrt(eigenvalues[1])],
    ]
    # U = A * V * S^-1
    U = multiply(multiply(A, V), inverse(S))
    
    V_transpose = transpose(V)
    return U, S, V_transpose

def reconstruct_from_svd(U, S, VT):
    # A = U * S * V_transpose
    return multiply(multiply(U, S), VT)

def truncate_svd(U, S, VT, k):
    # First k columns of U, first k singular values, first k rows of V_transpose.
    U_k = [
        [U[row][column] for column in range(k)]
        for row in range(len(U))
    ]
    S_k = [
        [S[row][column] for column in range(k)]
        for row in range(k)
    ]
    VT_k = VT[:k]
    return U_k, S_k, VT_k

'''
Explained Variance Ratio tells us the fraction of the total variance in the dataset captured by a particular principal component.

To derive it, we take advantage of SVD and Variance formula.
The sample variance of a single variable is given by: (1/(n-1)) * sum((x_i - mean)^2). With mean as 0, we get: (1/(n-1)) * sum(x_i^2).

To get EVR, we need to calculate the variance of each PCA component by getting the variance of its Principal Score, which is given by Z = X * V
Where X is the original data matrix and V is the matrix of eigenvectors.

Using SVD, X = U * S * V_transpose, and thus, Z becomes (U * S)

Applying variance forumla on Z, we end up with = (σ_i)^2 / (n-1) * sum(u_i^2).
U being an orthonormal matrix, Var(Z_i) = (σ_i)^2/ (n-1).

EVR is given by Var(Z_i) / sum(Var(Z_i) for i in range(n)), thus plugging in the values, we get:
EVR_i = (σ_i)^2/ sum((σ_j)^2) for j in range(n)
'''

def explained_variance_ratio(singular_values):
    squares = [value ** 2 for value in singular_values]
    total = sum(squares)
    evr = [square / total for square in squares]
    return evr


'''
Power Iteration is a brute force method to find the dominant eigenvalue and eigenvector of a matrix.

It works by iteratively multiplying the matrix by a random vector and normalizing the result.
After certain iterations, the vector will converge to the eigenvector corresponding to the dominant eigenvalue.

Then using the equation of eigenvalue itself A * v = λ * v, we can solve for λ.

To make things simple, this random vector will be unit vector.
'''

def power_iteration(A, max_iterations, tolerance):
    vector = [0.0] * len(A)
    vector[0] = 1.0

    for _ in range(max_iterations):
        product = [dot_product(row, vector) for row in A]
        length = vector_norm(product)
        next_vector = [value / length for value in product]
        change = vector_norm([
            next_vector[index] - vector[index] for index in range(len(vector))
        ])
        vector = next_vector
        if change < tolerance:
            break

    # A * v = λ * v, and v has length 1, so λ = v · (A * v)
    product = [dot_product(row, vector) for row in A]
    eigenvalue = dot_product(vector, product)
    return eigenvalue, vector