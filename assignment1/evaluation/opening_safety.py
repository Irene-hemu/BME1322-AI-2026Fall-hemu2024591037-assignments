"""独立于参赛 AI 的短强制胜开局筛查（至多攻击方三手 / 五个 ply）。"""
from functools import lru_cache

POLICY = 'quiet-v2-no-forced-win-in-5-ply-both-colors'

@lru_cache(maxsize=None)
def windows(n, k):
    result = []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for r in range(n):
            for c in range(n):
                if 0 <= r+(k-1)*dr < n and 0 <= c+(k-1)*dc < n:
                    result.append(sum(1 << ((r+i*dr)*n+c+i*dc) for i in range(k)))
    return tuple(result)

def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit

def forced_opening_attack(game, player):
    """若 player 先走可在三手内强制成线，返回首着，否则返回 None。

    全枚举首着与对手回应；最后两手以直接胜点/双胜点精确判定。
    对两个棋色分别假设先行筛查，用于保守排除预置强战术结构。
    无证书仅代表该搜索范围内未发现强制胜，不保证整盘均势。
    """
    n, k = game.board_size, game.win_length
    own = sum(1 << (r*n+c) for r in range(n) for c in range(n)
              if game.board[r][c] == player)
    other = sum(1 << (r*n+c) for r in range(n) for c in range(n)
                if game.board[r][c] == 3-player)
    full = (1 << (n*n))-1
    lines = windows(n, k)
    if own.bit_count()+3 < k:
        return None

    @lru_cache(maxsize=None)
    def features(a, b):
        wins = 0
        adjacency = {}
        for w in lines:
            if w & b:
                continue
            empty = w & ~a
            count = empty.bit_count()
            if count == 0:
                return True, 0, 0
            if count == 1:
                wins |= empty
            elif count == 2:
                u = empty & -empty
                v = empty ^ u
                adjacency[u] = adjacency.get(u, 0) | v
                adjacency[v] = adjacency.get(v, 0) | u
        forks = 0
        for u, neighbors in adjacency.items():
            if neighbors.bit_count() >= 2:
                forks |= u
        return False, wins, forks

    def win_in_two(a, b):
        won, direct, forks = features(a, b)
        if won or direct:
            return True
        lost, enemy_wins, _ = features(b, a)
        if lost or enemy_wins.bit_count() >= 2:
            return False
        # 必须先消除对手直接胜点；落子不会创造新的对手胜点。
        return bool(forks & enemy_wins) if enemy_wins else bool(forks)

    legal = full & ~(own | other)
    won, direct, _ = features(own, other)
    lost, _, _ = features(other, own)
    if won or lost:
        return None  # 终局由调用方单独排除。
    for first in bits(direct or legal):
        a = own | first
        if features(a, other)[0]:
            index = first.bit_length()-1
            return divmod(index, n)
        replies = legal ^ first
        if not replies:
            continue
        # 所有合法回应都不能逃脱，才输出强制胜证书。
        for reply in bits(replies):
            b = other | reply
            if features(b, a)[0] or not win_in_two(a, b):
                break
        else:
            index = first.bit_length()-1
            return divmod(index, n)
    return None


def quiet_rejection(game):
    if game.is_finished:
        return {'reason': 'terminal_position'}
    for player in (1, 2):
        move = forced_opening_attack(game, player)
        if move is not None:
            return {'reason': 'forced_win_within_5_ply', 'player': player,
                    'attack_move': list(move)}
    return None
