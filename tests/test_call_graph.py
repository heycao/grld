import numpy as np
import pytest
from grld.envs.call_graph import CallGraph

class TestCallGraph:
    def test_initialization(self):
        id = 1
        flow_matrix = np.zeros((5, 5))
        flow_matrix[0, 1] = 1 # 0 -> 1
        qos_limit_ms = 100.0
        data_size_kb = 50.0
        users_u = 5

        cg = CallGraph(
            id=id,
            flow_matrix=flow_matrix,
            qos_limit_ms=qos_limit_ms,
            data_size_kb=data_size_kb,
            users_u=users_u
        )

        assert cg.id == id
        assert np.array_equal(cg.flow_matrix, flow_matrix)
        assert cg.qos_limit_ms == qos_limit_ms
        assert cg.data_size_kb == data_size_kb
        assert cg.users_u == users_u
        assert cg.lam == float(users_u)
        assert cg.num_total_services == 5

    def test_active_nodes(self):
        # 0 -> 1, 3 is isolated, 2 -> 4
        flow_matrix = np.zeros((5, 5))
        flow_matrix[0, 1] = 1
        flow_matrix[2, 4] = 1
        
        cg = CallGraph(1, flow_matrix, 100, 50, 5)
        
        # Active nodes should be 0, 1, 2, 4. Node 3 is inactive.
        assert sorted(cg.active_nodes) == [0, 1, 2, 4]

    def test_topological_sort_linear(self):
        # 0 -> 1 -> 2
        flow_matrix = np.zeros((3, 3))
        flow_matrix[0, 1] = 1
        flow_matrix[1, 2] = 1
        
        cg = CallGraph(1, flow_matrix, 100, 50, 5)
        
        assert cg.execution_order == [0, 1, 2]

    def test_topological_sort_branching(self):
        # 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3
        flow_matrix = np.zeros((4, 4))
        flow_matrix[0, 1] = 1
        flow_matrix[0, 2] = 1
        flow_matrix[1, 3] = 1
        flow_matrix[2, 3] = 1
        
        cg = CallGraph(1, flow_matrix, 100, 50, 5)
        
        # 0 must be first, 3 must be last. 1 and 2 can be in any order in between.
        order = cg.execution_order
        assert order[0] == 0
        assert order[-1] == 3
        assert set(order[1:3]) == {1, 2}

    def test_disconnected_graph(self):
        # 0 -> 1, 2 -> 3
        flow_matrix = np.zeros((4, 4))
        flow_matrix[0, 1] = 1
        flow_matrix[2, 3] = 1
        
        cg = CallGraph(1, flow_matrix, 100, 50, 5)
        
        # All nodes active
        assert len(cg.execution_order) == 4
        # Relative ordering must be preserved
        assert cg.execution_order.index(0) < cg.execution_order.index(1)
        assert cg.execution_order.index(2) < cg.execution_order.index(3)

    def test_cycle_fallback(self):
        # 0 -> 1 -> 0 (cycle)
        flow_matrix = np.zeros((2, 2))
        flow_matrix[0, 1] = 1
        flow_matrix[1, 0] = 1
        
        cg = CallGraph(1, flow_matrix, 100, 50, 5)
        
        # Fallback is sorted active nodes
        assert cg.execution_order == [0, 1]
