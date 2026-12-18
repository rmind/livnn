/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_LIVNN_NN_H_
#define	_LIVNN_NN_H_

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#if defined(__cplusplus)
extern "C" {
#endif

struct tensor;
struct tensor_dim;
struct weights;

/*
 * NN structures to specify its architecture.
 */

typedef enum {
	WI_NONE = 0,		// Just zero
	WI_LECUN_NORMAL,	// LeCun (truncated-normal) for Sigmoid/Tanh
	WI_GLOROT_UNIFORM,	// Glorot/Xavier for Sigmoids
	WI_KAIMING_NORMAL,	// He/Kaiming for ReLU
} weight_init_func_t;

typedef enum {
	FUNC_NONE = 0,
	FUNC_SIGMOID,
	FUNC_TANH,
	FUNC_SILU,
	FUNC_RELU,
	FUNC_LEAKY_RELU,
	FUNC_SELU,

	_FUNC_COUNT,		// the number of functions
} activation_id_t;

typedef enum {
	L_NONE = 0,
	L_BINARY_CROSS_ENTROPY,
	L_MEAN_SQUARED_ERROR,

	_L_FUNC_COUNT,
} lossfunc_id_t;

/*
 * Optimizer specification.
 */

typedef enum {
	OPTIM_NONE = 0,
	OPTIM_SGD,		// Stochastic gradient descent (SGD)
	OPTIM_ADAMW,		// ADAM with decoupled weight decay
} optimizer_id_t;

typedef struct {
	optimizer_id_t	algo;
	float		learning_rate;
	float		l2_reg_strength;
	union {
		struct {
			float	momentum;
		} sgd;
		struct {
			float	weight_decay;
			float	beta1;
			float	beta2;
			float	epsilon;
			bool	coupled;
		} adamw;
	};
} optim_spec_t;

typedef struct {
	weight_init_func_t param_init;  // initialization function
	// Optional: custom initialization function (overrides param_init)
	void (*param_init_func)(struct weights *);
} weight_init_t;

#define	LAYER_PAD_HALFKSIZE	(-2)	// layer_spec_t::padding

struct layer_spec;
typedef struct layer_spec layer_spec_t;

struct layer_spec {
	/*
	 * Layer identifier.  Currently supported:
	 *
	 *	"aggregation"
	 *	"concat"
	 *	"scalar"
	 *	"conv2d"
	 *	"linear"
	 *	"batch-norm"
	 *	"activation"
	 *	"max-pool"
	 *	"avg-pool"
	 *	"softmax-loss"
	 *	"sigmoid-bce-loss"
	 *	"loss"
	 */
	const char *	type;
	const char *	label;

	/*
	 * Input tensor dimensions.  Must be specified for the input
	 * layers (i.e. layers without parents) and only for them.
	 */
	const struct tensor_dim *input;
	const weight_init_t *weight_init;

	union {
		struct {
			/*
			 * Convolutional layer.
			 *
			 * Filters and their size.
			 */
			unsigned	kernel_size;
			unsigned	filters;

			/* Padding and stride. */
			int		padding;
			unsigned	stride;
		};
		struct {
			/*
			 * Linear (fully connected).
			 */
			unsigned	outputs;
		};
		struct {
			/*
			 * Batch normalization.
			 */
			float		decay;
			float		epsilon;
			bool		force_stats_calc;
		};
		struct {
			/*
			 * Activation function.
			 */
			activation_id_t	activation;
		};
		struct {
			/*
			 * Aggregations and scalar operations.
			 */
			const char *	operation;
			float		c;
		};
		struct {
			/*
			 * "Loss" pseudo-layer.
			 */
			lossfunc_id_t	loss;
		};
	};
};

/*
 * Layer's adjacency list: an array of indexes to adjacent layers.
 * The indexes must indicate the positions in the nn_spec_t::layers array.
 * The array must be terminated with -1 value.
 *
 * The order of the edges, i.e. the order of the adjacency lists and the
 * order of the links within them, determines the order of the inputs of
 * the target layer.  The same layer may have multiple adjacency lists.
 */
typedef struct {
	unsigned		layer;
	int			links4[4];
	const int *		links;
} layer_links_t;

/*
 * nn_spec_t::flags:
 */
#define	NN_SEQUENTIAL		(0x01)  // implicitly link the next layer

typedef struct {
	uint32_t		flags;

	unsigned		batch_size;
	unsigned		epochs;

	/* Optimizer (optional; required only for training). */
	const optim_spec_t *	optimizer;

	/* Array of layers and its size. */
	const layer_spec_t *	layers;
	size_t			nlayers;

	/* Array of links (computational graph edges). */
	const layer_links_t *	links;
	size_t			nlinks;
} nn_spec_t;

/*
 * NN public API.
 */
struct nn;
typedef struct nn nn_t;

nn_t *		nn_create(const nn_spec_t *);
void		nn_destroy(nn_t *);

int		nn_init(nn_t *, bool);
int		nn_load(nn_t *, const char *);
int		nn_save(nn_t *, const char *);

int		nn_run(nn_t *, struct tensor *);

struct dataset;

int		nn_train(nn_t *, struct dataset *);

/*
 * Layer public API.
 */

struct layer;
typedef struct layer layer_t;

int		nn_feed_forward(nn_t *, layer_t *, struct tensor *);
int		nn_backprop(nn_t *, layer_t *, struct tensor *);

struct layer *	nn_lookup_layer(nn_t *, unsigned);

const char *	layer_get_label(const layer_t *);

struct tensor *	layer_get_output(const layer_t *);
struct tensor *	layer_get_gradient(const layer_t *, unsigned);

struct tensor *	layer_get_weights(const layer_t *, unsigned);
struct tensor *	layer_get_local_grads(const layer_t *, unsigned);

/*
 * Errors.
 */

typedef enum {
	/*
	 * WARNING: maintain ABI compatibility (do not reorder)!
	 */
	NN_ERR_SUCCESS		= 0,
	NN_ERR_FATAL,		// unspecified fatal error
	NN_ERR_SYSTEM,		// operating system error
	NN_ERR_INVALID,		// invalid parameter or value
} nn_err_t;

nn_err_t	nn_get_error(const nn_t *, const char **);

#if defined(__cplusplus)
}
#endif

#endif
