"""Resolve identities and discover named, possibly overlapping economic communities."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import blake2s
from itertools import combinations
from math import ceil, log1p
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from processing.culture_corpus import compact, normalized
from processing.culture_graph import density_partition, edge_keys, unpack_edges
from processing.culture_release import displayed_phrase
from processing.economic_catalog_learning import can_merge
from processing.economic_catalog_source import CHINESE_TITLE, DISPLAY


HAN = re.compile(r"[\u3400-\u9fff]+")
LATIN_WORDS = re.compile(r"[a-z][a-z0-9]*(?: [a-z][a-z0-9]*)*")
MIN_MEMBERS = {"products": 5, "games": 5, "movies": 3, "tourism": 3, "events": 4, "services": 3}
EDGE_FLOOR = .29
ORDINAL = re.compile(r"^(?:(?:20\d\d)\s*[年-]?\s*)?(?:第\s*(?:\d+|[一二三四五六七八九十百]+)\s*届\s*)")
MOVIE_SEGMENT = re.compile(r"[：:（(·\s]|之|[0-9]")
MARKETING = re.compile(r"包邮|到家|发货|官方旗舰|旗舰店|直播间|领[券劵]|满减|现货|包邮|可试吃|拍下")
EVENT_FRAGMENT = re.compile(r"^[届季场]|[届季场]$")
FILM_EDITION = re.compile(r"(?:大电影)?\s*(?:[1-9]\d?\s*(?:部|季)?|第[一二三四五六七八九十]+部)$")
FILM_PROGRAMME = re.compile(r"电影节|电影展|影展|影像周|首映礼|展映|回顾展")
GENERIC_PRODUCT = re.compile(r"^(?:其他|其它|通用|未分类|.*(?:品牌|目录))")


def object_id(domain, level, anchor):
    digest = blake2s(anchor.encode("utf-8"), digest_size=10).hexdigest()
    return f"eco:{domain}:{level[0]}:{digest}"


def graph_scores(features, edges, model, cutoff):
    left, right = edges
    edges_out = []
    weights_out = []
    identities = {}
    known = list(model.classes_)
    same, similar, related = (known.index(label) for label in ("same", "similar", "related"))
    for start in range(0, len(left), 65000):
        a, b = left[start:start + 65000], right[start:start + 65000]
        x = features.pair_features(a, b)
        probability = model.predict_proba(x).astype(np.float32)
        candidates = np.flatnonzero((probability[:, same] >= cutoff)
                                     & ((x[:, 3] >= .64) | (x[:, 5] == 1) | (x[:, 22] >= .68)))
        for k in candidates:
            if can_merge(features, a[k], b[k], x[k]):
                identities[(int(a[k]), int(b[k]))] = float(probability[k, same])
        # Identity is resolved independently. Same-title evidence here only contributes lexical similarity.
        weight = .42 * probability[:, similar] + .12 * probability[:, related] + .18 * x[:, 0] + .16 * x[:, 1] + .12 * np.maximum(x[:, 2], 0)
        tourism = features.domains[a] == tuple(DISPLAY).index("tourism")
        weight[tourism] += .18 * x[tourism, 1]
        compatible = np.fromiter((
            features.scopes[i] not in {"aggregate", "platform", "region"}
            and features.scopes[j] not in {"aggregate", "platform", "region"}
            and (features.objects[i].domain != "products"
                 or (features.scopes[i] == "product" and features.scopes[j] == "product"))
            for i, j in zip(a, b)
        ), bool)
        keep = compatible & (weight >= EDGE_FLOOR) & ((x[:, 0] >= .08) | (x[:, 1] >= .22))
        edges_out.append(edge_keys(a[keep], b[keep]))
        weights_out.append(weight[keep])
    return identities, np.concatenate(edges_out), np.concatenate(weights_out)


def resolve_identities(objects, candidates):
    """Join only complete groups of accepted identity links, retaining native scopes."""
    leader = np.arange(len(objects), dtype=np.int32)
    groups = {}
    for (i, j), score in sorted(candidates.items(), key=lambda e: (-e[1], e[0])):
        a, b = int(leader[i]), int(leader[j])
        if a == b:
            continue
        first, second = groups.get(a, [i]), groups.get(b, [j])
        if all(tuple(sorted((u, v))) in candidates for u in first for v in second):
            anchor = min(a, b)
            groups.pop(a, None)
            groups.pop(b, None)
            groups[anchor] = sorted(first + second)
            leader[groups[anchor]] = anchor
    return leader, groups


def collapsed_graph(leader, keys, scores):
    left, right = unpack_edges(keys)
    left, right = leader[left], leader[right]
    keep = left != right
    keys = edge_keys(left[keep], right[keep])
    if not len(keys):
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    return *unpack_edges(keys[starts]), np.maximum.reduceat(scores[keep][order], starts)


def phrase_forms(name, *, limit=100):
    raw = normalized(name)[:limit]
    phrases = set()
    for part in HAN.findall(raw):
        for size in range(2, min(9, len(part)) + 1):
            phrases.update(part[i:i + size] for i in range(len(part) - size + 1))
    for part in LATIN_WORDS.findall(raw):
        words = part.split()
        for size in range(1, min(len(words), 4) + 1):
            phrases.update(" ".join(words[i:i + size]) for i in range(len(words) - size + 1))
    return {phrase for phrase in phrases if len(phrase) > 2 or HAN.fullmatch(phrase)}


def phrase_boundaries(captions, term):
    before, after, matches = set(), set(), 0
    for raw in captions:
        i = raw.find(term)
        if i < 0:
            continue
        matches += 1
        stop = i + len(term)
        before.add(raw[i - 1] if i else " ")
        after.add(raw[stop] if stop < len(raw) else " ")
    return min(len(before), len(after)), matches


@dataclass(slots=True)
class Community:
    domain: str
    name: str
    category: str
    members: set
    aliases: list
    support: float
    score: float
    basis: str = "graph"
    economic_id: str = field(init=False)

    def __post_init__(self):
        key = f"{compact(self.name)}:{compact(self.category)}"
        self.economic_id = object_id(self.domain, "general", key)


def characterize(domain, nodes, objects, global_categories, internal, functions, geographies):
    group_size = len(nodes)
    needed = MIN_MEMBERS[domain]
    if group_size < needed or internal < (.36 if domain in {"games", "products", "events"} else .32):
        return None
    rows = [objects[i] for i in nodes]
    category_counts = Counter(category for row in rows for category in set(row.categories))
    category, category_n = min(category_counts.items(), key=lambda p: (-p[1], p[0])) if category_counts else ("", 0)
    if domain == "services":
        nodes = [i for i in nodes if category in objects[i].categories]
        if len(nodes) < needed or len(nodes) / group_size < .66:
            return None
        group_size = len(nodes)
        rows = [objects[i] for i in nodes]
    by_category_label = Counter()
    documents, terms = [], Counter()
    literals = defaultdict(Counter)
    place_words = {normalized(value.removesuffix("市")) for row in rows for value in row.cities}
    known_entities = Counter(normalized(term) for row in rows for term in set((*row.ips, *row.series)))
    captions = []
    for row in rows:
        raw = ORDINAL.sub("", row.name) if domain in {"movies", "events"} else row.name
        captions.append(raw)
        documents.append(normalized(raw))
        terms.update(phrase_forms(raw))
        fields = {v for value in row.categories for v in re.split(r"\s*/\s*", value) if len(v) > 1}
        fields.update(row.series)
        fields.update(row.ips)
        fields.update(CHINESE_TITLE.findall(raw))
        for value in sorted(fields):
            term = normalized(value)
            if term and len(term) >= 2:
                by_category_label[term] += 1
                literals[term][value] += 1
    minimum_support = max(3, ceil(group_size * (.62 if domain in {"games", "movies", "events"} else .52)))
    names = []
    # Complete category, series and titles are a separate source of evidence from recurring n-grams.
    for term in sorted(terms.keys() | by_category_label.keys()):
        occurrences, field_support = terms[term], by_category_label[term]
        support = max(occurrences, field_support)
        if support < minimum_support:
            continue
        if term.isdecimal() or not term.replace(" ", "").isalpha():
            continue
        latin = not HAN.search(term)
        length = len(term.split()) if latin else len(term)
        available_in_domain = global_categories.get(term, 0)
        generic_field = available_in_domain >= global_categories["*"] * .09
        ubiquitous_title = global_categories["title:" + term] >= global_categories["*"] * .125
        if term in place_words or compact(term) in geographies:
            continue
        if domain == "products" and (MARKETING.search(term) or (
            category_n < .54 * group_size and known_entities[term] < minimum_support
        )):
            continue
        if domain == "services" and field_support < minimum_support:
            continue
        if domain == "events" and (EVENT_FRAGMENT.search(term) or (
            (ubiquitous_title or available_in_domain >= global_categories["*"] * .19)
            and known_entities[term] < minimum_support
        )):
            continue
        if (domain == "events" and not latin and length == 3 and field_support < minimum_support
                and max(global_categories["title:" + term[:2]], global_categories["title:" + term[1:]])
                >= global_categories["*"] * .125):
            continue
        # Sharing one title fragment does not establish a film series or a
        # gameplay theme. Require boundaries or an independently recorded tag.
        if domain == "movies":
            prefix = sum(normalized(caption).startswith(term) for caption in captions)
            branches = sum(bool(re.search(r"[\d：:（(·]|之", caption)) and
                           normalized(MOVIE_SEGMENT.split(caption, 1)[0]) == term for caption in captions)
            if (length < (2 if latin else 3) or prefix < minimum_support
                    or branches < max(2, ceil(.30 * group_size))):
                continue
        if domain == "games" and field_support < minimum_support:
            if latin:
                words = term.split()
                if len(set(words) - ENGLISH_STOP_WORDS) < 2 or words[-1] in ENGLISH_STOP_WORDS:
                    continue
            elif length <= 2 and category_n < .60 * group_size:
                continue
        if generic_field and (latin or occurrences < minimum_support):
            continue
        borders, witnessed = phrase_boundaries(documents, term)
        if latin and length == 1 and field_support < minimum_support:
            if len(term) < 5 or support < max(4, ceil(group_size * .68)):
                continue
        elif not latin and field_support < minimum_support and borders < 2 and occurrences != len(documents):
            continue
        phrase_prior = .6 + .1 * min(length, 5) + .29 * min(1, field_support / max(1, support))
        if latin and length >= 2:
            phrase_prior += .11
        if available_in_domain:
            phrase_prior /= 1 + .13 * log1p(available_in_domain / group_size)
        if field_support == 0 and witnessed and borders == 1 and length <= 2:
            phrase_prior *= .70
        names.append((support / group_size * phrase_prior, term, support))
    if not names and domain == "tourism":
        functional = Counter(term for node in nodes for term in functions[node])
        if functional and category_n >= .66 * group_size:
            label, support = min(functional.items(), key=lambda item: (-item[1], item[0]))
            if support >= .75 * group_size:
                places = Counter(city for row in rows for city in row.cities)
                city = min(places, key=lambda value: (-places[value], value)) if places else ""
                name = city.removesuffix("市") + label if places[city] >= .66 * group_size else label
                return Community(domain, name, category or DISPLAY[domain], set(nodes), [label],
                                 support / group_size, float(internal))
    if not names:
        return None
    names.sort(key=lambda x: (-x[0], -x[2], x[1]))
    # Discard repeated fragments when a longer complete expression has comparable support.
    chosen = []
    for weight, term, support in names[:70]:
        if any(term != other and term in other and other_count >= .88 * support
               and len(other) <= len(term) + (8 if term.isascii() else 4)
               and other_score >= .91 * weight for other_score, other, other_count in names[:70]):
            continue
        if any(term in old or old in term for _, old, _ in chosen):
            continue
        chosen.append((weight, term, support))
        if len(chosen) == 5:
            break
    if not chosen:
        return None

    def display(term):
        if literals[term]:
            return min(literals[term], key=lambda x: (-literals[term][x], len(x), x))
        compacted = term.replace(" ", "")
        spelling = Counter(displayed_phrase(raw.name, compacted) for raw, reading in zip(rows, documents)
                           if term in reading)
        return min(spelling, key=lambda x: (-spelling[x], len(x), x)) if spelling else term

    topic = chosen[0][1]
    name = display(topic)
    witnesses = {i for i in nodes if compact(topic) in compact(objects[i].name)
                 or any(normalized(c) == topic for value in (*objects[i].categories, *objects[i].series, *objects[i].ips)
                        for c in re.split(r"\s*/\s*", value))}
    if domain in {"games", "movies", "events"}:
        if len(witnesses) < needed:
            return None
        nodes = sorted(witnesses)
    if not category or category_n < .40 * group_size:
        category = rows[0].categories[0] if domain in {"tourism", "services"} and rows[0].categories else DISPLAY[domain]
    return Community(domain, name, category, set(nodes), [display(p) for _, p, _ in chosen],
                     chosen[0][2] / group_size, float(internal))


def film_families(objects):
    """Propose series from independent edition or subtitle boundaries."""
    clusters = defaultdict(list)
    for i, row in enumerate(objects):
        if row.domain != "movies" or row.metric_scope != "title" or FILM_PROGRAMME.search(row.name):
            continue
        head, *subtitle = re.split(r"[：:·（(]", row.name, maxsplit=1)
        stem = head.strip() if head.strip().isdigit() else FILM_EDITION.sub("", head).strip()
        label = compact(stem)
        if len(label) >= 3 and (label.isdecimal() and subtitle or not label.isdecimal()):
            clusters[label].append((i, stem, bool(subtitle) or stem != head))
    for rows in clusters.values():
        members = {i for i, _, _ in rows}
        variants = {compact(objects[i].name) for i in members}
        if len(variants) >= 3 and sum(branch for _, _, branch in rows) >= 2:
            name = min((s for _, s, _ in rows), key=lambda s: (len(s), s))
            yield Community("movies", name, DISPLAY["movies"], members, [name], 1., 0., "series")


def functional_communities(objects, functions):
    """Group corroborated functions across titles, preserving the source scope."""
    cohorts = defaultdict(set)
    for i, row in enumerate(objects):
        if not functions[i]:
            continue
        kind, domain = row.metric_scope, row.domain
        if domain == "games" and kind == "title":
            for role in functions[i]:
                cohorts[domain, DISPLAY[domain], role].add(i)
        elif domain == "products" and kind == "product" and row.categories:
            category = row.categories[0]
            if not GENERIC_PRODUCT.search(category):
                for role in functions[i]:
                    cohorts[domain, category, role].add(i)
        elif domain == "tourism":
            labels = [name for name in row.categories if re.search(r"游客|分区旅游|4A.*景区|国内旅游", name)]
            if kind == "region" and labels:
                for role in functions[i]:
                    cohorts[domain, labels[0], role].add(i)
            elif kind == "site":
                for role in functions[i]:
                    cohorts[domain, "具名景区", role].add(i)
    roles_by_category = Counter((d, c) for (d, c, _), members in cohorts.items()
                                if len(members) >= max(5, MIN_MEMBERS[d]))
    for (domain, category, role), members in sorted(cohorts.items()):
        if len(members) < (18 if domain == "games" else MIN_MEMBERS[domain]):
            continue
        if len({compact(objects[i].name) for i in members}) < MIN_MEMBERS[domain]:
            continue
        if domain == "games":
            name = role if "游戏" in role else f"{role}游戏"
        elif domain == "tourism":
            name = f"{category}·{role}" if category == "具名景区" else category
        else:
            name = f"{category}·{role}" if roles_by_category[domain, category] > 1 else category
        yield Community(domain, name, category, members, [role], 1., 0., "function")


def discover_communities(objects, left, right, scores, functions, confirmed, leader):
    size = len(objects)
    if not len(scores):
        return [], {}
    degrees = np.bincount(left, minlength=size) + np.bincount(right, minlength=size)
    pressure = np.maximum(1., np.log1p(degrees) / 3.5) ** .2
    membership = density_partition(size, left, right, scores, .132, pressure)
    same = membership[left] == membership[right]
    totals = np.bincount(membership[left[same]], weights=scores[same])
    counts = np.bincount(membership[left[same]])
    groups = defaultdict(list)
    for i in np.flatnonzero(degrees):
        groups[membership[i]].append(int(i))
    global_categories = defaultdict(Counter)
    geographies = {compact(name) for row in objects for city in row.cities
                   for name in (city, city.removesuffix("市")) if len(name) >= 2}
    for i in np.flatnonzero(degrees):
        row = objects[i]
        global_categories[row.domain]["*"] += 1
        tokens = {normalized(part) for category in row.categories for part in re.split(r"\s*/\s*", category)}
        global_categories[row.domain].update(tokens)
        if row.domain == "events":
            global_categories[row.domain].update({
                "title:" + run[start:start + size] for run in HAN.findall(row.name)
                for size in (2, 3) for start in range(len(run) - size + 1)
            })
    owners, accepted = {}, {}
    for label, nodes in groups.items():
        if label >= len(counts) or not counts[label]:
            continue
        domain = objects[nodes[0]].domain
        community = characterize(domain, nodes, objects, global_categories[domain], totals[label] / counts[label],
                                 functions, geographies)
        if community is None:
            continue
        code = community.economic_id
        if code in accepted:
            previous = accepted[code]
            total = len(previous.members) + len(community.members)
            previous.support = (previous.support * len(previous.members) + community.support * len(community.members)) / total
            previous.score = (previous.score * len(previous.members) + community.score * len(community.members)) / total
            previous.members.update(community.members)
        else:
            accepted[code] = community
        owners.update((i, code) for i in community.members)
    nominations = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    for u, v, weight in zip(left[scores >= .45], right[scores >= .45], scores[scores >= .45]):
        au, av = owners.get(int(u)), owners.get(int(v))
        if au == av:
            continue
        for item, target in ((int(u), av), (int(v), au)):
            if target:
                n = nominations[item][target]
                n[0] += 1
                n[1] += float(weight)
    parents = defaultdict(list)
    for i, code in owners.items():
        parents[i].append(code)
    for i, proposals in nominations.items():
        row = objects[i]
        title = compact(" ".join([row.name, *row.series, *row.categories]))
        ranked = sorted(((mass / count, code) for code, (count, mass) in proposals.items()
                         if count >= 2 and compact(accepted[code].name) in title
                         and (row.domain != "services" or accepted[code].category in row.categories)
                         and (row.domain != "movies" or compact(row.name).startswith(compact(accepted[code].name)))),
                        key=lambda edge: (-edge[0], edge[1]))
        for _, code in ranked[:2]:
            accepted[code].members.add(i)
            parents[i].append(code)
    # Supplement local graph communities with independently evidenced uses.
    # Both membership paths share the same IDs, parent links and release table.
    for community in (*film_families(objects), *functional_communities(objects, confirmed)):
        community.members = {int(leader[i]) for i in community.members}
        if len(community.members) < MIN_MEMBERS[community.domain]:
            continue
        witnessed = np.zeros(size, dtype=bool)
        witnessed[list(community.members)] = True
        inside = witnessed[left] & witnessed[right]
        if community.basis == "series" and np.count_nonzero(inside) < 2:
            continue
        community.score = float(scores[inside].mean()) if inside.any() else 0.
        code = community.economic_id
        if prior := accepted.get(code):
            if community.members <= prior.members:
                continue
            prior.members.update(community.members)
            prior.basis = community.basis
            prior.aliases = list(dict.fromkeys([*prior.aliases, *community.aliases]))
        else:
            accepted[code] = community
        for node in sorted(community.members):
            if code not in parents[node]:
                parents[node].append(code)
    return list(accepted.values()), dict(parents)
