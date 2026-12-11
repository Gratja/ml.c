#include <stddef.h>
#ifndef VECTOR_H
#define VECTOR_H

typedef struct
{
	float *data;
	size_t length;
	size_t capacity;
} Vector;

void print_vec(Vector *vec);
void vec_remove(float arg, Vector *vec);
void push(float arg, Vector *vec);
void pop(Vector *vec);
void init(float init_arr[], size_t s, Vector *vec);
void zeros(int length, Vector *vec);
void empty_init(Vector *vec);
void free_vec(Vector *vec);

#endif
