#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "vector.h"

#define INPUT_LAYER_SIZE 2
#define HIDDEN_LAYER_SIZE 2
#define OUTPUT_LAYER_SIZE 1

/* helper functions */

float random(float min, float max)
{
	float scale = (float)rand() / RAND_MAX; // [0.0, 1.0]
	return min + scale * (max - min); 			
}


/* data */

int x1[] = {1,1,0,0};
int x2[] = {0,1,1,0};
int y[] = {1,0,1,0};

/* activation function */
float sigmoid(float z)
{
	return 1 / (1 + exp(-z));
}

float relu(float z)
{
	if (z > 0.0)
	{
		return z;
	}
	else
	{
		return 0.0;
	}
}

/* define layers */
Vector W1;
Vector W2;
Vector B1;
Vector B2;





int main()
{
	// seed for reproducibility
	srand(69);
	
	init(&W1);
	init(&W2);
	init(&B2);
	init(&B1);

	// zero init for biases
	zeros(HIDDEN_LAYER_SIZE, &B1);
	zeros(OUTPUT_LAYER_SIZE, &B2);

	//random init for weight vectors
	
	
}
