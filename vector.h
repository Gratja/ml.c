#include <stddef.h>
#ifndef VECTOR_H
#define VECTOR_H

typedef struct
{
	float *data;
	size_t length;
	size_t capacity;
} Vector;

void print_arr(Vector *vec);
void vec_remove(float arg, Vector *vec);
void push(float arg, Vector *vec);
void pop(Vector *vec);
void init(Vector *vec);
void zeros(int length, Vector *vec);

#endif
