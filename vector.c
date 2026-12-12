#include <stdio.h>
#include <stdlib.h>
#include "vector.h"
#include <string.h>

void print_vec(Vector *vec)
{
	printf("{");
	for (int k = 0; k < (int)vec->length; k++)
	{
		printf("%f ", vec->data[k]);
	}
	printf("}\n");
}

void vec_remove(float arg, Vector *vec)
{
	int i;
	for (i = 0; vec->data[i] != arg && i < (int)vec->length; i++)
	{
		continue;
	}
	for (int k = i + 1; k < (int)vec->length; k++)
	{
		vec->data[k - 1] = vec->data[k];
	}
	vec->data[vec->length - 1] = vec->data[vec->length];
	vec->data[vec->length] = 0.0;
	vec->length--;
}

void push(float arg, Vector *vec)
{
	if (vec->length + 1 >= (vec->capacity / sizeof(vec->data[0])))
	{
		float *temp = realloc(vec->data, vec->capacity * 2);
		if (temp == NULL)
		{
			printf("ALLOC FAILED");
			free(vec->data);
			return;
		}
		vec->capacity *= 2;
		vec->data = temp;
	}
	vec->data[vec->length] = arg;
	vec->length++;
}

void pop(Vector *vec)
{
	vec->data[vec->length - 1] = 0.00;
	vec->length -= 1;
}

void init(float init_arr[], size_t s, Vector *vec)
{
	vec->data = malloc(s);
	if (vec->data == NULL)
	{
		printf("ALLOC FAILED");
		free(vec->data);
	}
	memcpy(vec->data, init_arr, s);
	vec->length = s / sizeof(float);
	vec->capacity = s;
}

void zeros(int length, Vector *vec)
{
	for (int i = 0; i < length; i++)
	{
		push(0.0, vec);
	}
}

void free_vec(Vector *vec)
{
	free(vec->data);
	vec->data = NULL;
	vec->length = 0;
	vec->capacity = 0;
}

void empty_init(Vector *vec)
{
	vec->data = malloc(1 * sizeof(float));
	if (vec->data == NULL)
	{
		printf("ALLOC FAILED");
		free(vec->data);
	}
	vec->length = 0;
	vec->capacity = 1 * sizeof(float);
}

/* Example usage */
// int main()
// {
// 	empty_init(&v1);
// 	for (float i = 0.0; i <= 5.0; i += 1.0)
// 	{
// 		push(i, &v1);
// 	}
// 	vec_remove(4.0,&v1);
// 	print_arr(&v1);
// 	pop(&v1);
// 	print_arr(&v1);
// 	free(v1.data);
// 	return 0;
// }
