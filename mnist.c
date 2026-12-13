#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "vector.h"
#include <string.h>

#define INPUT_LAYER_SIZE 2
#define HIDDEN_LAYER_SIZE 8
#define OUTPUT_LAYER_SIZE 1
#define EPOCHS 200

typedef struct
{
	float dw1[HIDDEN_LAYER_SIZE][INPUT_LAYER_SIZE];
	float db1[HIDDEN_LAYER_SIZE];
	float dw2[HIDDEN_LAYER_SIZE]; // dw2 has HIDDEN_LAYER_SIZE entries (a1 has that length)
	float db2;
} grad;

/* helper functions */

void zero_grad(grad *g)
{
	memset(g, 0, sizeof(*g));
}


float random(float min, float max)
{
	float scale = (float)rand() / RAND_MAX; // [0.0, 1.0]
	return min + scale * (max - min);
}

void random_fill(int length, Vector *vec, int fan_in, int fan_out)
{
	float limit = sqrtf(6.0f / (float)(fan_in + fan_out));
	for (int i = 0; i < length; i++)
	{
		float scale = (float)rand() / (float)RAND_MAX;
		float rand_n = -limit + scale * (2.0f * limit);
		push(rand_n, vec);
	}
}

float dot(Vector *a, Vector *b)
{
	if (a->length != b->length)
	{
		printf("ERR: CAN'T DOT DIFF SIZES, tried dot %zu and %zu\n", a->length, b->length);
		return -69.0;
	}
	float sum = 0.0f;
	for (int i = 0; i < (int)a->length; i++)
	{
		sum += a->data[i] * b->data[i];
	}
	return sum;
}

/* data */
int m = 4;
// xor dataset
float x_data[4][2] = {{1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}, {0.0f, 0.0f}};
float y_data[] = {1.0f, 0.0f, 1.0f, 0.0f};

Vector X[4];
Vector y;

float lr = 0.05;

/* activation function */
float sigmoid(float z)
{
	return 1.0f / (1.0f + expf(-z));
}

float relu(float z)
{
	if (z > 0.0f)
	{
		return z;
	}
	else
	{
		return 0.0f;
	}
}

float relu_grad(float z)
{
	return z > 0.0 ? 1.0 : 0.0;
}

/* define layers */
Vector W1[HIDDEN_LAYER_SIZE];
Vector W2[OUTPUT_LAYER_SIZE];
Vector B1;
Vector B2;

/* forward pass */
void forward_pass(Vector *X, Vector *a1, Vector *a2, Vector *z1, Vector *z2)
{
	// We loop by number of hidden layers because thats how many biases there are
	for (int i = 0; i < HIDDEN_LAYER_SIZE; i++)
	{
		float zi = dot(&W1[i], X) + B1.data[i];
		z1->data[i] = zi;
		float activated_i = relu(zi);
		a1->data[i] = activated_i;
	}

	for (int i = 0; i < OUTPUT_LAYER_SIZE; i++)
	{
		float z2i = dot(&W2[i], a1) + B2.data[i];
		z2->data[i] = z2i;
		float activated_2_i = sigmoid(z2i);
		a2->data[i] = activated_2_i;
	}
}

void backward_pass(float y, Vector *x, Vector *a1, Vector *a2, Vector *z1, Vector w2[], grad *gradients)
{
	/* backprop here */
	/* chain rule so we gotta make all these derivatives */

	float delta = (a2->data[0]) - y;
	Vector dw2;
	empty_init(&dw2);
	for (int j = 0; j < (int)a1->length; j++)
	{
		float dw2j = delta * a1->data[j];
		push(dw2j, &dw2);
	}

	float db2 = delta;

	Vector dw1[HIDDEN_LAYER_SIZE];
	Vector db1;
	empty_init(&db1);

	for (int i = 0; i < HIDDEN_LAYER_SIZE; i++)
	{
		float delta1 = w2[0].data[i] * delta * relu_grad(z1->data[i]);
		empty_init(&dw1[i]);
		for (int j = 0; j < INPUT_LAYER_SIZE; j++)
		{
			float dw1ij = delta1 * x->data[j];
			push(dw1ij, &dw1[i]);
		}
		push(delta1, &db1);
	}

	for (int i = 0; i < HIDDEN_LAYER_SIZE; i++)
	{
		for (int j = 0; j < INPUT_LAYER_SIZE; j++)
		{
			gradients->dw1[i][j] += dw1[i].data[j];
		}
		gradients->db1[i] += db1.data[i];
		gradients->dw2[i] += dw2.data[i];
	}
	gradients->db2 += db2;

}

// void train(int epochs)
// {
// 	/* train loop --> */
// 	/* epochs -> {forward, backward} */
//
// }

int main()
{

	/* setup */
	// seed for reproducibility
	srand(1);

	for (int i = 0; i < m; i++)
	{
		init(x_data[i], sizeof(x_data[i]), &X[i]);
	}

	init(y_data, sizeof(y_data), &y);

	empty_init(&B2);
	empty_init(&B1);

	// zero init for biases
	zeros(HIDDEN_LAYER_SIZE, &B1);
	zeros(OUTPUT_LAYER_SIZE, &B2);

	// random init for weight vectors
	for (int i = 0; i < HIDDEN_LAYER_SIZE; i++)
	{
		empty_init(&W1[i]);
		random_fill(INPUT_LAYER_SIZE, &W1[i], INPUT_LAYER_SIZE, HIDDEN_LAYER_SIZE);
	}
	for (int i = 0; i < OUTPUT_LAYER_SIZE; i++)
	{
		empty_init(&W2[i]);
		random_fill(HIDDEN_LAYER_SIZE, &W2[i], HIDDEN_LAYER_SIZE, OUTPUT_LAYER_SIZE);
	}

	// empty activation and aggregation vectors inited to be populated
	Vector a1, a2, z1, z2;
	a1.data = malloc(sizeof(float) * HIDDEN_LAYER_SIZE);
	z1.data = malloc(sizeof(float) * HIDDEN_LAYER_SIZE);
	a2.data = malloc(sizeof(float) * OUTPUT_LAYER_SIZE);
	z2.data = malloc(sizeof(float) * OUTPUT_LAYER_SIZE);
	a1.length = z1.length = HIDDEN_LAYER_SIZE;
	z2.length = a2.length = OUTPUT_LAYER_SIZE;
	a1.capacity  = z1.capacity = sizeof(float) * HIDDEN_LAYER_SIZE;
	a2.capacity  = z2.capacity = sizeof(float) * HIDDEN_LAYER_SIZE;

	if (a1.data == NULL || a2.data == NULL || z1.data == NULL || z2.data == NULL)
	{
		printf("ALLOC FAILED");
		return 1;					
	}

	grad gradients;
	zero_grad(&gradients);
	
	for (int epoch = 0; epoch < EPOCHS; epoch++)
	{


		// stores gradients
		for (int i = 0; i < m; i++)
		{
			// empty init cache values	
			forward_pass(&X[i], &a1, &a2, &z1, &z2);
			backward_pass(y.data[i], &X[i], &a1, &a2, &z1, W2, &gradients);
		}

		for (int i = 0; i < HIDDEN_LAYER_SIZE; i++)
		{
			for (int j = 0; j < INPUT_LAYER_SIZE; j++)
			{
				W1[i].data[j] -= lr * (gradients.dw1[i][j] / m);
			}
			B1.data[i] -= lr * (gradients.db1[i] / m);
			W2[0].data[i] -= lr * (gradients.dw2[i] / m);
		}
		B2.data[0] -= lr * (gradients.db2 / m);
	}

	
	for (int i = 0; i < m; i++)
	{
		forward_pass(&X[i], &a1, &a2, &z1, &z2);
		print_vec(&a2);
	}
}
