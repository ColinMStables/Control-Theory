import random
import copy
import itertools

class Topology():

    def __init__(self, elements : list = None):
        self.elements = elements
        self._topology = None

    @property
    def topology(self):
        return self._topology

    @topology.setter
    def topology(self, x : set):
        self._topology = x

    @topology.getter
    def topology(self):
        return self._topology

    def generate_random_topology(self):
        self._topology = {frozenset({e for e in self.elements})}

        for e in self.elements:
            if(random.random() < 0.5):
                self._topology.add(frozenset(random.sample(self.elements, random.randint(1, len(self.elements) - 1))))

        unchanging_topology = copy.copy(self._topology)

        for t_1 in unchanging_topology:
            for t_2 in unchanging_topology:
                if(t_1.union(t_2) not in self._topology):
                    self._topology.add(t_1.union(t_2))

        unchanging_topology = copy.copy(self._topology)

        for t_1 in unchanging_topology:
            for t_2 in unchanging_topology:
                if(t_1.intersection(t_2) not in self._topology):
                    self._topology.add(t_1.intersection(t_2))

        unchanging_topology = copy.copy(self._topology)

        for t_1 in unchanging_topology:
            for t_2 in unchanging_topology:
                if(t_1.union(t_2) not in self._topology):
                    self._topology.add(t_1.union(t_2))

        self._topology.add(frozenset())

    def find_coarse_basis(self):
        if not self._topology:
            return None

        basis_sets = set()

        for x in self.elements:
            # All open sets containing x
            containing = [U for U in self._topology if x in U]

            if not containing:
                continue  # should not happen in a valid topology

            # Intersection of all open neighborhoods of x
            smallest = set.intersection(*map(set, containing))
            basis_sets.add(frozenset(smallest))

        basis = Basis(self.elements)
        basis.basis = basis_sets
        return basis
    
    def greedy_basis(self):
        requirements = {(x, U) for U in self.topology for x in U}
        B = set()

        while requirements:
            best = max(self.topology, key=lambda O: sum(
                1 for (x, U) in requirements if x in O and O <= U
            ))
            B.add(best)

            requirements = {
                (x, U) for (x, U) in requirements
                if not (x in best and best <= U)
            }

        return B


    def __str__(self):
        return f"{self._topology}"

    def __len__(self):
        if self._topology == None:
            return 0
        return len(self._topology)
    
class Basis():

    def __init__(self, elements : list):

        for e in elements:
            self._basis = {frozenset({e}) for e in elements}

    @property
    def basis(self):
        return self._basis
    
    @basis.setter
    def basis(self, x):
        self._basis = x
        return self._basis
    
    def generate_topology(self):
        t = Topology()
        t.topology = set()

        self._union_basis_to_topology(t.topology)
        
        return t
    
    def _union_basis_to_topology(self, topology):

        for b in self.basis:
            topology.add(frozenset(b))

        for r in range(2, len(self.basis) + 1):
            for combo in itertools.combinations(self.basis, r):
                union_set = set()
                for s in combo:
                    union_set.update(s)
                topology.add(frozenset(union_set))
        
        return topology

    def __str__(self):
        return f"{self.basis}"
    
    def __len__(self):
        return len(self.basis)

if __name__ == "__main__":
    t = [i for i in range(0,40)]
    T = Topology(t)
    T.generate_random_topology()
    print(T)
    print(len(T))
    B = Basis(t)
    B.basis =  T.greedy_basis()
    print(B)
    print(len(B))
    print(B.generate_topology())
    T_new = B.generate_topology()
    T_new.topology.add(frozenset())
    print(T_new)
    print(len(T_new))
    print(T_new.topology.difference(T.topology))

