/*
 * Unit tests: layer graph interface.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <string.h>

#define	_NN_PRIVATE
#include "nn.h"
#include "layer.h"

#include "helpers.h"

static void
walk(layer_graph_t *graph, unsigned di, FILE *fp)
{
	const bool forw = (di == LAYER_ITER_FORW);
	layer_iter_t *iter;
	layer_t *l;

	iter = layer_iter_create(graph, NULL, di);
	while ((l = layer_iter_next(iter)) != NULL) {
		layer_t **links = forw ? l->links : l->parents;
		unsigned n = forw ? l->nlinks : l->nparents;

		fprintf(fp, "%s%s",
		    (l->flags & L_NN_IN) ? ">" : "",
		    l->spec->label);
		if (n) {
			fprintf(fp, "[->");
			for (unsigned i = 0; i < n; i++) {
				ASSERT(links[i]);
				fprintf(fp, " %s", links[i]->spec->label);
			}
			fprintf(fp, "]");
		}
		if ((l->flags & L_NN_OUT) != 0) {
			fprintf(fp, "#");
		}
		fputs("; ", fp);
	}
	layer_iter_destroy(iter);
}

static char *
walk_trail(layer_graph_t *graph, unsigned direction)
{
	size_t trail_len = 0;
	char *trail = NULL;
	FILE *fp;

	fp = open_memstream(&trail, &trail_len);
	walk(graph, direction, fp);
	fclose(fp);
	return trail;
}

static void
test_run_walk(const layer_spec_t *specs, size_t n1,
    const layer_links_t *edges, size_t n2, unsigned walk,
    const char *expected_output)
{
	nn_t *nn = get_dummy_nn();
	layer_graph_t graph = layer_graph_load(nn, specs, n1, edges, n2);
	char *result = walk_trail(&graph, walk);

	if (strcmp(result, expected_output) != 0) {
		printf("Result:\n%s\nExpected:\n%s\n", result, expected_output);
		abort();
	}
	layer_graph_destroy(&graph);
	nn_destroy(nn);
	free(result);
}

static void
test_case_00(void)
{
	/*
	 * Test case: single node.
	 *
	 *	─► A
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = { .type = "dummy", .label = "A" },
	};
	const char *forw_trail = ">A#; ";
	const char *back_trail = ">A#; ";

	test_run_walk(layer_specs, __arraycount(layer_specs),
	    NULL, 0, LAYER_ITER_FORW, forw_trail);
	test_run_walk(layer_specs, __arraycount(layer_specs),
	    NULL, 0, LAYER_ITER_BACK, back_trail);
}


static void
test_case_01(void)
{
	/*
	 * Test case: basic sequence.
	 *
	 *	─► A ─► B ─► C
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = { .type = "dummy", .label = "A" },
		[1] = { .type = "dummy", .label = "B" },
		[2] = { .type = "dummy", .label = "C" },
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 0,  // A
			.links4 = { 1, -1 },  // -> B
		},
		{
			.layer = 1,  // B
			.links4 = { 2, -1 },  // -> C
		},
	};
	const char *forw_trail = ">A[-> B]; B[-> C]; C#; ";
	const char *back_trail = "C[-> B]#; B[-> A]; >A; ";

	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_FORW, forw_trail);
	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_BACK, back_trail);
}

static void
test_case_02(void)
{
	/*
	 * Test case: multiple edges.
	 *
	 *	   ┌───► B ───┐
	 *	   │          │
	 *	─► A ──► C ───┼─► E
	 *	   |          │
	 *	   └───► D ───┘
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = { .type = "dummy", .label = "A" },
		[1] = { .type = "dummy", .label = "B" },
		[2] = { .type = "dummy", .label = "C" },
		[3] = { .type = "dummy", .label = "D" },
		[4] = { .type = "dummy", .label = "E" },
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 0,  // A
			.links4 = { 1, 2, 3, -1 },  // -> B, C, D
		},
		{
			.layer = 1,  // B
			.links4 = { 4, -1 },  // -> E
		},
		{
			.layer = 2,  // C
			.links4 = { 4, -1 },  // -> E
		},
		{
			.layer = 3,  // D
			.links4 = { 4, -1 },  // -> E
		},
	};
	const char *forw_trail =
	    ">A[-> B C D]; D[-> E]; C[-> E]; B[-> E]; E#; ";
	const char *back_trail =
	    "E[-> B C D]#; B[-> A]; C[-> A]; D[-> A]; >A; ";

	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_FORW, forw_trail);
	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_BACK, back_trail);
}

static void
test_case_03(void)
{
	/*
	 * Test case: duplicate edges.
	 *
	 *	   ┌────┐
	 *	   │    ▼
	 *	─► A    B
	 *	   │    ▲
	 *	   └────┘
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = { .type = "dummy", .label = "A" },
		[1] = { .type = "dummy", .label = "B" },
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 0,  // A
			.links4 = { 1, 1, -1 },  // -> B, B
		},
	};
	const char *forw_trail = ">A[-> B B]; B#; ";
	const char *back_trail = "B[-> A A]#; >A; ";

	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_FORW, forw_trail);
	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_BACK, back_trail);
}

static void
test_case_04(void)
{
	/*
	 * Test case: shortcut branch.
	 *
	 *	A ──► B ──► C
	 *	│           ▲
	 *	└───────────┘
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = { .type = "dummy", .label = "A" },
		[1] = { .type = "dummy", .label = "C" },
		[2] = { .type = "dummy", .label = "B" },
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 0,  // A
			.links4 = { 2, -1 },  // -> B
		},
		{
			.layer = 2,  // B
			.links4 = { 1, -1 },  // -> C
		},
		{
			.layer = 0,  // A
			.links4 = { 1, -1 },  // -> C
		},
	};
	const char *forw_trail = ">A[-> B C]; B[-> C]; C#; ";
	const char *back_trail = "C[-> B A]#; B[-> A]; >A; ";

	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_FORW, forw_trail);
	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_BACK, back_trail);
}

static void
test_case_05(void)
{
	/*
	 * Test case: cascading with multiple output nodes.
	 *
	 *	─► A ──► B
	 *	   |
	 *	   ├───► C ──► D
	 *	   │     │
	 *	   │     └───► E ──► F
	 *	   │           ▲
	 *	   └───► G ────┘
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = { .type = "dummy", .label = "A" },
		[1] = { .type = "dummy", .label = "B" },
		[2] = { .type = "dummy", .label = "C" },
		[3] = { .type = "dummy", .label = "D" },
		[4] = { .type = "dummy", .label = "E" },
		[5] = { .type = "dummy", .label = "F" },
		[6] = { .type = "dummy", .label = "G" },
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 0,  // A
			.links4 = { 6, 1, 2, -1 },  // -> B, C, G
		},
		{
			.layer = 2,  // C
			.links4 = { 3, 4, -1 },  // -> D, E
		},
		{
			.layer = 4,  // E
			.links4 = { 5, -1 },  // -> F
		},
		{
			.layer = 6,  // G
			.links4 = { 4, -1 },  // -> E
		},
	};
	const char *forw_trail =
	    ">A[-> G B C]; C[-> D E]; D#; B#; G[-> E]; E[-> F]; F#; ";
	const char *back_trail =
	    "F[-> E]#; E[-> G C]; G[-> A]; B[-> A]#; D[-> C]#; C[-> A]; >A; ";

	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_FORW, forw_trail);
	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_BACK, back_trail);
}

static void
test_case_06(void)
{
	/*
	 * Test case: cycle.
	 *
	 *	─► A ──► B ──► C
	 *	   ▲     │
	 *	   └─────┘
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = { .type = "dummy", .label = "A" },
		[1] = { .type = "dummy", .label = "B" },
		[2] = { .type = "dummy", .label = "C" },
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 0,  // A
			.links4 = { 1, -1 },  // -> B
		},
		{
			.layer = 1,  // B
			.links4 = { 2, -1 },  // -> C
		},
		{
			.layer = 1,  // B
			.links4 = { 0, -1 },  // -> A
		},
	};
	nn_t *nn = get_dummy_nn();
	layer_graph_t graph = layer_graph_load(nn,
	    layer_specs, __arraycount(layer_specs),
	    adjacency_lists, __arraycount(adjacency_lists));
	TASSERT(graph.index_layers == NULL);
	nn_destroy(nn);
}

static void
test_case_07(void)
{
	/*
	 * Test case: multi-branch input with two output nodes.
	 *
	 *	─► A ──► C ──► F ─► H
	 *	   │     ▲     │
	 *	   ▼     │     ▼
	 *	   B ──► D ──► E ─► G
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = { .type = "dummy", .label = "A" },
		[1] = { .type = "dummy", .label = "B" },
		[2] = { .type = "dummy", .label = "C" },
		[3] = { .type = "dummy", .label = "D" },
		[4] = { .type = "dummy", .label = "E" },
		[5] = { .type = "dummy", .label = "F" },
		[6] = { .type = "dummy", .label = "G" },
		[7] = { .type = "dummy", .label = "H" },
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 5,  // F
			.links4 = { 7, 4, -1 },  // -> H, E
		},
		{
			.layer = 4,  // E
			.links4 = { 6, -1 },  // -> G
		},
		{
			.layer = 2,  // C
			.links4 = { 5, -1 },  // -> F
		},
		{
			.layer = 3,  // D
			.links4 = { 2, 4, -1 },  // -> C, E
		},
		{
			.layer = 0,  // A
			.links4 = { 1, 2, -1 },  // -> B, C
		},
		{
			.layer = 1,  // B
			.links4 = { 3, -1 },  // -> D
		},
	};
	const char *forw_trail =
	    ">A[-> B C]; B[-> D]; D[-> C E]; "
	    "C[-> F]; F[-> H E]; E[-> G]; G#; H#; ";
	const char *back_trail =
	    "H[-> F]#; G[-> E]#; E[-> D F]; "
	    "F[-> C]; C[-> D A]; D[-> B]; B[-> A]; >A; ";

	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_FORW, forw_trail);
	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_BACK, back_trail);
}

static void
test_case_08(void)
{
	/*
	 * Test case: two graphs.
	 *
	 *	─► A ──► B
	 *
	 *	─► C ──► D
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = { .type = "dummy", .label = "A" },
		[1] = { .type = "dummy", .label = "B" },
		[2] = { .type = "dummy", .label = "C" },
		[3] = { .type = "dummy", .label = "D" },
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 0,  // A
			.links4 = { 1, -1 },  // -> B
		},
		{
			.layer = 2,  // C
			.links4 = { 3, -1 },  // -> D
		},
	};
	const char *forw_trail = ">C[-> D]; D#; >A[-> B]; B#; ";
	const char *back_trail = "B[-> A]#; >A; D[-> C]#; >C; ";

	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_FORW, forw_trail);
	test_run_walk(layer_specs, __arraycount(layer_specs), adjacency_lists,
	    __arraycount(adjacency_lists), LAYER_ITER_BACK, back_trail);
}

static void
test_layer_label(void)
{
	static const layer_spec_t layer_specs[] = {
		[0] = {
			.label = "A",
			.type = "conv2d",
			.filters = 3,
			.kernel_size = 2,
			.stride = 1,
			.padding = 0,
		},
	};
	static const nn_spec_t test_spec = {
		.input = { 0 },
		.layers = layer_specs,
		.nlayers = __arraycount(layer_specs),
	};
	nn_t *nn = nn_create(&test_spec);
	const layer_t *l = nn_lookup_layer(nn, 0);
	TASSERT(l->label);
	TASSERT(strcmp(l->label, "A/0/conv2d:2x2x3-s1") == 0);
	nn_destroy(nn);
}

int
main(void)
{
	test_case_00();
	test_case_01();
	test_case_02();
	test_case_03();
	test_case_04();
	test_case_05();
	test_case_06();
	test_case_07();
	test_case_08();
	test_layer_label();
	puts("OK");
	return 0;
}
