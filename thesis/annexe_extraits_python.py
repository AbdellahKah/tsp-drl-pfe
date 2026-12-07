# Extraits pedagogiques, non scripts des experiences v1.1/v1.2

import math
import random


def euclidean(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def tour_cost(tour, dist):
    return sum(dist[tour[i]][tour[(i + 1) % len(tour)]]
               for i in range(len(tour)))


def generate_instance(n, seed=42):
    rng = random.Random(seed)
    cities = [(rng.random(), rng.random()) for _ in range(n)]
    dist = [[euclidean(cities[i], cities[j])
             for j in range(n)] for i in range(n)]
    return cities, dist

def bellman_held_karp(dist):
    n = len(dist)
    if n == 1:
        return 0.0, [0]
    inf = float('inf')
    dp = [[inf] * n for _ in range(1 << n)]
    parent = [[-1] * n for _ in range(1 << n)]
    dp[1][0] = 0.0

    for mask in range(1, 1 << n, 2):
        for u in range(n):
            if not (mask & (1 << u)) or dp[mask][u] == inf:
                continue
            for v in range(1, n):
                if mask & (1 << v):
                    continue
                nxt = mask | (1 << v)
                value = dp[mask][u] + dist[u][v]
                if value < dp[nxt][v]:
                    dp[nxt][v] = value
                    parent[nxt][v] = u

    mask = (1 << n) - 1
    last = min(range(1, n),
               key=lambda u: dp[mask][u] + dist[u][0])
    cost = dp[mask][last] + dist[last][0]
    tour = []
    while last != -1:
        tour.append(last)
        previous = parent[mask][last]
        mask ^= 1 << last
        last = previous
    tour.reverse()
    return cost, tour

def nearest_neighbor(dist, start=0):
    n = len(dist)
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    while unvisited:
        current = tour[-1]
        nxt = min(unvisited, key=lambda j: dist[current][j])
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour

def two_opt(tour, dist):
    n, best = len(tour), tour[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                before = (dist[best[i-1]][best[i]]
                          + dist[best[j]][best[(j+1) % n]])
                after = (dist[best[i-1]][best[j]]
                         + dist[best[i]][best[(j+1) % n]])
                if after < before - 1e-10:
                    best[i:j+1] = best[i:j+1][::-1]
                    improved = True
    return best

def three_opt_segment(tour, dist):
    # Pedagogical 3-cut search, using full costs.
    best = tour[:]
    n = len(best)
    improved = True
    while improved:
        improved = False
        for i in range(n - 2):
            if improved:
                break
            for j in range(i + 1, n - 1):
                if improved:
                    break
                for k in range(j + 1, n):
                    a, b = best[:i+1], best[i+1:j+1]
                    c, d = best[j+1:k+1], best[k+1:]
                    candidates = [a + b[::-1] + c + d,
                                  a + b + c[::-1] + d,
                                  a + c + b + d,
                                  a + c[::-1] + b + d,
                                  a + c + b[::-1] + d,
                                  a + b[::-1] + c[::-1] + d,
                                  a + c[::-1] + b[::-1] + d]
                    candidate = min(candidates,
                                    key=lambda t: tour_cost(t, dist))
                    if tour_cost(candidate, dist) < tour_cost(best, dist) - 1e-10:
                        best = candidate
                        improved = True
                        break
    return best

def simulated_annealing(dist, T_init=1000.0,
                        T_min=1e-3, alpha=0.995,
                        n_iter_per_temp=100):
    n = len(dist)
    current = nearest_neighbor(dist)
    current_cost = tour_cost(current, dist)
    best, best_cost = current[:], current_cost
    temperature = T_init
    while temperature > T_min:
        for _ in range(n_iter_per_temp):
            i, j = sorted(random.sample(range(n), 2))
            neighbor = current[:]
            neighbor[i:j+1] = neighbor[i:j+1][::-1]
            candidate_cost = tour_cost(neighbor, dist)
            delta = candidate_cost - current_cost
            if delta < 0 or random.random() < math.exp(-delta / temperature):
                current, current_cost = neighbor, candidate_cost
            if current_cost < best_cost:
                best, best_cost = current[:], current_cost
        temperature *= alpha
    return best, best_cost

def genetic_algorithm(dist, pop_size=100, n_gen=500,
                      mutation_rate=0.02, tournament_k=5):
    n = len(dist)
    population = [random.sample(range(n), n)
                  for _ in range(pop_size)]

    def tournament():
        sample = random.sample(population, tournament_k)
        return min(sample, key=lambda t: tour_cost(t, dist))

    def ox1(p1, p2):
        a, b = sorted(random.sample(range(n), 2))
        child = [None] * n
        child[a:b+1] = p1[a:b+1]
        remaining = [v for v in p2 if v not in child]
        positions = [i for i in range(n) if child[i] is None]
        for idx, value in zip(positions, remaining):
            child[idx] = value
        return child

    best = min(population, key=lambda t: tour_cost(t, dist))
    best_cost = tour_cost(best, dist)
    for _ in range(n_gen):
        new_pop = [best[:]]
        while len(new_pop) < pop_size:
            child = ox1(tournament(), tournament())
            if random.random() < mutation_rate:
                i, j = random.sample(range(n), 2)
                child[i], child[j] = child[j], child[i]
            new_pop.append(child)
        population = new_pop
        current = min(population, key=lambda t: tour_cost(t, dist))
        if tour_cost(current, dist) < best_cost:
            best, best_cost = current[:], tour_cost(current, dist)
    return best, best_cost

def ant_colony(dist, n_ants=20, n_iter=100,
               alpha=1.0, beta=2.0, rho=0.5):
    n = len(dist)
    eta = [[0 if i == j else 1 / max(dist[i][j], 1e-12)
            for j in range(n)] for i in range(n)]
    tau = [[1.0] * n for _ in range(n)]
    best, best_cost = None, float('inf')
    for _ in range(n_iter):
        candidates = []
        for _ in range(n_ants):
            start = random.randrange(n)
            tour, remaining = [start], set(range(n)) - {start}
            while remaining:
                i = tour[-1]
                options = sorted(remaining)
                weights = [tau[i][j]**alpha * eta[i][j]**beta
                           for j in options]
                j = random.choices(options, weights=weights)[0]
                tour.append(j)
                remaining.remove(j)
            cost = tour_cost(tour, dist)
            candidates.append((tour, cost))
            if cost < best_cost:
                best, best_cost = tour[:], cost
        for i in range(n):
            for j in range(n):
                tau[i][j] *= 1 - rho
        for tour, cost in candidates:
            for i in range(n):
                u, v = tour[i], tour[(i+1) % n]
                tau[u][v] += 1 / cost
                tau[v][u] += 1 / cost
    return best, best_cost
