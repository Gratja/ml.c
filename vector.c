#include <stdio.h>
#include <stdlib.h>
#include "vector.h"



Vector v1;

void print_arr(Vector *vec)
{
	printf("{");
	for (int k = 0; k < (int) vec->length; k++)
	{
		printf("%f ", vec->data[k]);		
	}	
	printf("}\n");
}



void vec_remove(float arg, Vector *vec)
{
	int i;
	for (i = 0; vec->data[i] != arg && i < (int) vec->length; i++)
	{
		continue;
	}
	for (int k = i+1; k < (int) vec->length; k++)
	{
		vec->data[k-1] = vec->data[k];								
	}
	vec->data[vec->length-1] = vec->data[vec->length];
	vec->data[vec->length] = 0.0;
	vec->length--;
}

void push(float arg, Vector *vec)
{
	if (vec->length + 1 == (vec->capacity / sizeof(vec->data[0])))
	{
		float *temp = realloc(vec->data, vec->capacity * 2);
		if (temp == NULL)
		{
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

void init(Vector *vec)
{
	vec->data = malloc(1 * sizeof(float));
	vec->length = 0;
	vec->capacity = sizeof(float);
}

void zeros(int length, Vector *vec)
{
	for(int i = 0; i < length; i++)
	{
		push(0.0, vec);
	}
}

/* Example usage */
// int main()
// {
// 	init(&v1);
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
