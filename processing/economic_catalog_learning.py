"""Text representations, relation learning and multi-label demand inference."""

from collections import Counter, defaultdict
from itertools import combinations
import re
from zlib import crc32

from gensim.models import Word2Vec
import numpy as np
from rapidfuzz import process
from rapidfuzz.fuzz import ratio, token_set_ratio
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from processing.culture_corpus import compact, normalized, words
from processing.culture_graph import edge_keys, embedding_center, sparse_cosines, unpack_edges
from processing.economic_catalog_source import DISPLAY, family_tokens


SEED = 665
RELATIONS = ("same", "similar", "related", "unrelated")
NUMBER = re.compile(r"(?:[a-z]{1,8}[-_]?)?\d+(?:[.\-]\d+)?(?:[a-z]{1,5}|件|个|支|袋|套|克|毫升|升|寸|米|盒|卷|版|代|色)?")
CAPACITY = re.compile(r"\d+(?:\.\d+)?\s*(?:gb|tb|ml|kg|mm|cm|g|克|毫升|升|寸|件|套|个|支|袋|盒|卷)")
CANCELLED = re.compile(r"取消|延期|待定")
ADDRESS = re.compile(r"路|街|镇|大道|\d+号")
DESTINATION = re.compile(r"旅游|景区|游客")
LISTING_TAGS = {"indie", "earlyaccess", "freetoplay", "casual"}


def stable_hash(value):
    return crc32(value.encode("utf-8"))


def csr_cosines(matrix, left, right):
    return sparse_cosines(left, right, matrix.data, matrix.indices, matrix.indptr)


def first_identifier(row):
    branch = row.entity_id.split(":", 1)[1]
    for prefix in ("steam-", "endata-", "cfl-", "itra-"):
        if branch.startswith(prefix):
            return prefix
    return ""


def common(a, b):
    return bool(a and b and not a.isdisjoint(b))


class Representations:
    def __init__(self, objects, originals):
        self.objects = objects
        self.n = originals
        self.names = [row.title for row in objects]
        self.compact_names = [name.replace(" ", "") for name in self.names]
        documents = [row.document() for row in objects]
        shapes = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True,
                                 dtype=np.float32)
        contexts = TfidfVectorizer(analyzer=words, min_df=2, sublinear_tf=True, dtype=np.float32)
        shapes.fit(self.names[:originals])
        contexts.fit(documents[:originals])
        self.shape = shapes.transform(self.names).tocsr()
        self.context = contexts.transform(documents).tocsr()
        self.shape.sort_indices()
        self.context.sort_indices()
        sentences = [words(value) for value in documents]
        model = Word2Vec(sentences[:originals], vector_size=36, window=6, min_count=3, epochs=6, sg=0,
                         workers=1, seed=SEED, hashfxn=stable_hash).wv
        center = embedding_center(model)
        vectors = np.zeros((len(objects), model.vector_size), dtype=np.float32)
        index = model.key_to_index
        for i, sentence in enumerate(sentences):
            terms = sorted({index[w] for w in sentence if w in index})
            if terms:
                vectors[i] = model.vectors[terms].mean(axis=0) - center
        self.vectors = normalize(vectors)
        self.domains = np.fromiter((tuple(DISPLAY).index(row.domain) for row in objects), np.int8)
        self.structures = []
        self.scopes = [row.metric_scope for row in objects]
        self.authority = [first_identifier(row) for row in objects]
        self.event_core = list(self.compact_names)
        for row, name in zip(objects, self.names):
            self.structures.append((
                family_tokens(*row.aliases), row.scopes,
                family_tokens(*(re.sub(r"[（）()]", "/", b) for b in row.brands)), family_tokens(*row.ips),
                family_tokens(*row.series), family_tokens(*(city.removesuffix("市") for city in row.cities)),
                family_tokens(*row.venues), family_tokens(*row.editions),
                frozenset(row.sources), frozenset(NUMBER.findall(name)),
                frozenset(token.replace(" ", "") for token in CAPACITY.findall(name)),
            ))
        for i, row in enumerate(objects):
            if row.domain == "events":
                core = self.event_core[i]
                for city in row.cities:
                    for prefix in (compact(city), compact(city.removesuffix("市"))):
                        if prefix:
                            core = core.removeprefix(prefix)
                self.event_core[i] = core

    def pair_features(self, left, right):
        first = [self.names[i] for i in left]
        second = [self.names[i] for i in right]
        char = csr_cosines(self.shape, left, right)
        context = csr_cosines(self.context, left, right)
        semantic = np.einsum("ij,ij->i", self.vectors[left], self.vectors[right])
        edit = process.cpdist(first, second, scorer=ratio, dtype=np.float32) / 100
        token = process.cpdist(first, second, scorer=token_set_ratio, dtype=np.float32) / 100
        typed = (np.arange(len(DISPLAY))[None, :] == self.domains[left, None]).astype(np.float32)
        structured = np.empty((len(left), 17), dtype=np.float32)
        for k, (i, j) in enumerate(zip(left, right)):
            a, category, brand, ip, series, city, venue, edition, source, numbers, size = self.structures[i]
            b, other_cat, other_brand, other_ip, other_series, other_city, other_venue, other_edition, other_source, other_numbers, other_size = self.structures[j]
            name, other = self.compact_names[i], self.compact_names[j]
            dates, other_dates = self.objects[i].dates, self.objects[j].dates
            close_date = min((abs((d - e).days) for d in dates for e in other_dates), default=None)
            structured[k] = (
                common(a, b), common(category, other_cat), common(brand, other_brand), common(ip, other_ip),
                common(series, other_series), common(city, other_city), common(venue, other_venue),
                common(edition, other_edition), common(source, other_source), name in other or other in name,
                bool(numbers and other_numbers and numbers != other_numbers), common(numbers, other_numbers),
                bool(size and other_size and size != other_size), self.scopes[i] == self.scopes[j],
                close_date == 0, close_date is not None and close_date <= 3,
                min(len(name), len(other)) / max(len(name), len(other), 1),
            )
        cores = process.cpdist([self.event_core[i] for i in left], [self.event_core[i] for i in right],
                               scorer=ratio, dtype=np.float32) / 100
        return np.column_stack((char, context, semantic, edit, token, structured, cores, typed))

    def attribute_features(self):
        structural = DictVectorizer(dtype=np.float32).fit_transform([
            {f"{row.domain}:{scope}": .65, **{f"{row.domain}:{tag}": .75 for tag in attribute_tags(row)}}
            for row, scope in zip(self.objects, self.scopes)
        ])
        return hstack((self.shape * .75, self.context, csr_matrix(self.vectors * .55), structural), format="csr")


def top_terms(matrix, limit):
    indices, data, ptr = [], [], [0]
    for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        cols, values = matrix.indices[start:end], matrix.data[start:end]
        if len(cols) > limit:
            selected = np.argpartition(values, -limit)[-limit:]
            cols, values = cols[selected], values[selected]
        indices.extend(cols)
        data.extend(values)
        ptr.append(len(data))
    return csr_matrix((np.asarray(data, np.float32), indices, ptr), shape=matrix.shape)


def retrieve_pairs(features, *, neighbors=14):
    """Bound candidate retrieval by token posting size and nearest neighbors."""
    corpus = hstack((features.shape[:features.n] * .85, features.context[:features.n] * .55), format="csr")
    blocks = []
    for domain_index, domain in enumerate(DISPLAY):
        original = np.flatnonzero(features.domains[:features.n] == domain_index)
        local = corpus[original]
        df = np.bincount(local.indices, minlength=local.shape[1])
        maximum = max(18, min(320, len(original) // 11))
        keep = (2 <= df) & (df <= maximum)
        if not keep.any():
            continue
        local = normalize(local[:, keep])
        lookup = local.T.tocsc()
        query = top_terms(local, 20)
        pairs = []
        for start in range(0, len(original), 512):
            scores = (query[start:start + 512] @ lookup).tocsr()
            for offset, (p, q) in enumerate(zip(scores.indptr[:-1], scores.indptr[1:])):
                node = start + offset
                cols, values = scores.indices[p:q], scores.data[p:q]
                chosen = (cols != node) & (values >= .12)
                cols, values = cols[chosen], values[chosen]
                if len(cols) > neighbors:
                    cols = cols[np.lexsort((cols, -values))[:neighbors]]
                if len(cols):
                    pairs.append(edge_keys(original[node], original[cols]))
        if pairs:
            blocks.append(np.concatenate(pairs))
        groups = defaultdict(set)
        for i in original:
            for alias in features.structures[i][0]:
                if len(alias) >= 3:
                    groups[alias].add(i)
        exact = [(i, j) for members in groups.values() if 2 <= len(members) <= 18
                 for i, j in combinations(sorted(members), 2)]
        if exact:
            blocks.append(edge_keys(*np.asarray(exact, dtype=np.int32).T))
        print(f"{domain} 候选检索完成", flush=True)
    return unpack_edges(np.unique(np.concatenate(blocks))) if blocks else (
        np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    )


def can_merge(features, i, j, x):
    """Identity requires independent anchors and rejects version, place and scope conflicts."""
    a, b = features.objects[i], features.objects[j]
    if a.entity_id == b.entity_id:
        return True
    scope = features.scopes[i]
    if a.domain != b.domain or scope != features.scopes[j] or scope in {"aggregate", "region", "fixture"}:
        return False
    authority = features.authority[i]
    if authority and authority == features.authority[j]:
        return False
    left, _, brand, _, _, city, _, edition, sources, numbers, size = features.structures[i]
    right, _, other_brand, _, _, other_city, _, other_edition, other_sources, other_numbers, other_size = features.structures[j]
    if city and other_city and not common(city, other_city):
        return False
    if edition and other_edition and not common(edition, other_edition):
        return False
    if size and other_size and size != other_size:
        return False
    # The model sees both actual brand matches and conflicting numerical identifiers.
    # Marketplace listings require branded discriminators beyond a copied catalogue caption.
    if a.domain == "products":
        return (scope == "product" and not common(sources, other_sources) and common(brand, other_brand)
                and not (numbers and other_numbers and numbers != other_numbers)
                and (x[3] >= .74 or common(left, right)))
    if a.domain == "events":
        event_end = not (a.end_dates and b.end_dates) or min(abs((x - y).days) for x in a.end_dates for y in b.end_dates) <= 1
        venue_compatible = (not (a.venues and b.venues) or any(
            ADDRESS.search(u) or ADDRESS.search(v) or ratio(compact(u), compact(v)) >= 68
            for u in a.venues for v in b.venues
        ))
        return bool(x[19] and event_end and venue_compatible and common(city, other_city)
                    and bool(CANCELLED.search(a.name)) == bool(CANCELLED.search(b.name))
                    and (x[22] >= .60 or x[3] >= .66 or (x[9] and x[11] and x[4] >= .57)))
    if a.domain == "movies":
        return bool(common(left, right) and (x[20] or not (a.dates and b.dates)))
    if a.domain == "games":
        return bool((common(left, right) or x[3] >= .9)
                    and not (numbers and other_numbers and numbers != other_numbers)
                    and not (authority != features.authority[j] and authority == "steam-")
                    and not (authority != features.authority[j] and features.authority[j] == "steam-"))
    return bool(common(left, right) and (not city or not other_city or common(city, other_city)))


def identity_metrics(expected, predicted):
    return {key: round(float(value), 6) for key, value in {
        "precision": precision_score(expected, predicted, zero_division=0),
        "recall": recall_score(expected, predicted, zero_division=0),
        "f1": f1_score(expected, predicted, zero_division=0),
        "true": np.sum(expected), "predicted": np.sum(predicted),
        "false_merges": np.sum(predicted & ~expected),
    }.items()}


def fit_relations(features, pairs):
    left, right = (np.asarray([row[k] for row in pairs], np.int32) for k in ("a", "b"))
    x = features.pair_features(left, right)
    partitions = np.asarray([row["split"] for row in pairs])
    labels = np.asarray([row["label"] for row in pairs])
    train, validation, test = (partitions == part for part in ("train", "validation", "test"))
    model = RandomForestClassifier(n_estimators=240, min_samples_leaf=2, max_features=.75,
                                   class_weight="balanced_subsample", n_jobs=4, random_state=SEED)
    model.fit(x[train], labels[train])
    probs = model.predict_proba(x)
    same = probs[:, list(model.classes_).index("same")]
    gate = np.asarray([can_merge(features, i, j, v) for i, j, v in zip(left, right, x)])
    truth = labels == "same"
    cross_id = np.asarray([features.objects[i].entity_id != features.objects[j].entity_id
                           for i, j in zip(left, right)])
    validate_cross = validation & cross_id
    calibration = [(cut, identity_metrics(truth[validate_cross],
                                          ((same >= cut) & gate)[validate_cross]))
                   for cut in (.44, .50, .56, .62, .68, .74, .80, .86, .92)]
    feasible = [(cut, values) for cut, values in calibration if values["precision"] >= .94]
    cutoff = max(feasible, key=lambda pair: (pair[1]["recall"], pair[0]))[0] if feasible else .72
    decided = (same >= cutoff) & gate
    baseline = np.asarray([
        features.compact_names[i] == features.compact_names[j] for i, j in zip(left, right)
    ])
    research = {
        "threshold": cutoff,
        "samples": {split: dict(Counter(labels[partitions == split])) for split in ("train", "validation", "test")},
        "validation_cross_id": identity_metrics(truth[validate_cross], decided[validate_cross]),
        "test_all": identity_metrics(truth[test], decided[test]),
        "test_baseline": identity_metrics(truth[test], baseline[test]),
        "test_cross_id": identity_metrics(truth[test & cross_id], decided[test & cross_id]),
        "test_cross_id_baseline": identity_metrics(truth[test & cross_id], baseline[test & cross_id]),
        "test_relations": classification_report(labels[test], model.predict(x[test]), labels=list(RELATIONS),
                                                zero_division=0, output_dict=True),
        "test_errors": [{"left": row["left"], "right": row["right"], "label": row["label"],
                         "note": row["note"], "probability": round(float(score), 3)}
                        for row, expected, pred, score, held in zip(pairs, truth, decided, same, test)
                        if held and expected != pred],
    }
    return model, cutoff, research


def choose_threshold(probabilities, expected):
    def score(cut):
        predicted = probabilities >= cut
        micro = f1_score(expected, predicted, average="micro", zero_division=0)
        macro = f1_score(expected, predicted, average="macro", zero_division=0)
        return .65 * micro + .35 * macro, cut

    return max((.40, .46, .52, .58, .64, .70, .76), key=score)


def multi_metrics(expected, predicted, classes):
    tested = expected.any(axis=0)
    return {
        "micro_f1": float(f1_score(expected, predicted, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(expected[:, tested], predicted[:, tested], average="macro", zero_division=0)),
        "labels": classification_report(expected, predicted, target_names=list(classes),
                                        zero_division=0, output_dict=True),
    }


def attribute_tags(row):
    return {compact(tag) for value in (*row.categories, *row.taxonomy)
            for tag in re.split(r"\s*/\s*", value) if compact(tag)}


def trusted_attributes(labels, train, truth, tags):
    families = defaultdict(lambda: defaultdict(list))
    for pos in np.flatnonzero(train):
        for tag in tags[labels[pos]["i"]]:
            families[tag][labels[pos]["family"]].append(pos)
    rates = {tag: np.mean([truth[rows].mean(axis=0) for rows in groups.values()], axis=0)
             for tag, groups in families.items()}
    return rates, {tag: rate >= .84 for tag, rate in rates.items() if len(families[tag]) >= 2}


def fit_attributes(features, labels):
    x = features.attribute_features()
    ids = np.asarray([r["i"] for r in labels])
    splits = np.asarray([r["split"] for r in labels])
    train, validation, test = (splits == part for part in ("train", "validation", "test"))
    objects = features.objects[:features.n]
    tags = [{(row.domain, tag) for tag in attribute_tags(row)} for row in objects]
    tag_count = Counter(tag for terms in tags for tag in terms)
    game_objects = np.count_nonzero(features.domains[:features.n] == tuple(DISPLAY).index("games"))
    # Common platform and genre tags add context. Specific uses need additional evidence.
    tags = [{tag for tag in terms if tag[0] != "games" or (
        tag_count[tag] <= .13 * game_objects and tag[1] not in LISTING_TAGS
    )}
            for terms in tags]
    nodes_by_domain = [np.flatnonzero(features.domains[:features.n] == d) for d in range(len(DISPLAY))]
    train_by_domain = [np.flatnonzero(train & (features.domains[ids] == d)) for d in range(len(DISPLAY))]
    documentary = np.asarray([
        (features.scopes[i] != "software"
         and (row.domain != "tourism" or features.scopes[i] != "region"
              or any(DESTINATION.search(category) for category in row.categories)))
        for i, row in enumerate(objects)
    ])
    matches = defaultdict(list)
    scope_samples = defaultdict(list)
    for pos in np.flatnonzero(train):
        row = features.objects[ids[pos]]
        scope_samples[row.domain, row.metric_scope].append(pos)
        for category in row.categories:
            matches[row.domain, compact(category)].append(pos)
    predictions, reports, confirmed_functions = {}, {}, None
    for head in ("functions", "demand_types"):
        binarizer = MultiLabelBinarizer()
        truth = binarizer.fit_transform([row[head] for row in labels])
        if np.any(truth[train].sum(axis=0) == 0):
            raise ValueError(f"{head} 存在训练集中未覆盖的标注")
        model = OneVsRestClassifier(LogisticRegression(C=7, solver="liblinear", class_weight="balanced",
                                                       random_state=SEED), n_jobs=1)
        model.fit(x[ids[train]], truth[train])
        probabilities = model.predict_proba(x[:features.n]).astype(np.float32)
        rates, trusted = trusted_attributes(labels, train, truth, tags)
        supported = np.zeros_like(probabilities, dtype=bool)
        literal = np.zeros_like(supported)
        exact = np.zeros_like(supported)
        for i, terms in enumerate(tags):
            for tag in terms.intersection(trusted):
                exact[i] |= trusted[tag]
            for tag in terms.intersection(rates):
                supported[i] |= rates[tag] >= .60
        for domain, nodes, labelled in zip(DISPLAY, nodes_by_domain, train_by_domain):
            references = features.shape[ids[labelled]].T.tocsc()
            contexts = features.context[ids[labelled]].T.tocsc()
            labels_here = truth[labelled]
            positive = [(col, np.flatnonzero(labels_here[:, col]), np.flatnonzero(~labels_here[:, col].astype(bool)))
                        for col in np.flatnonzero(labels_here.any(axis=0))]
            for start in range(0, len(nodes), 2048):
                batch = nodes[start:start + 2048]
                similarity = (features.shape[batch] @ references).toarray()
                contextual = (features.context[batch] @ contexts).toarray()
                for col, examples, negatives in positive:
                    lexical = similarity[:, examples].max(axis=1)
                    literal[batch, col] = lexical >= .16
                    supported[batch, col] |= literal[batch, col]
                    nearest = contextual[:, examples].max(axis=1)
                    if domain != "games" and len(negatives):
                        contrary = contextual[:, negatives].max(axis=1)
                        supported[batch, col] |= (nearest >= .18) & (nearest >= contrary + .025)
                    elif domain == "games" and binarizer.classes_[col] == "交互娱乐":
                        # A gameplay category can support generic interaction, even
                        # when it is too broad to establish the particular use.
                        supported[batch, col] |= [
                            any(tag not in LISTING_TAGS for tag in attribute_tags(objects[i]))
                            for i in batch
                        ]
        # An identified theatrical work explicitly supports viewing. Learn
        # that shared scope from independent film families' uniform annotation.
        cinema = scope_samples["movies", "title"]
        if len({labels[i]["family"] for i in cinema}) >= 3:
            exact[nodes_by_domain[tuple(DISPLAY).index("movies")]] |= (
                truth[cinema].mean(axis=0) >= .95
            )
            exact[np.asarray(features.scopes[:features.n]) == "aggregate"] = False
        probabilities[~(supported | exact)] = 0
        game_rows = features.domains[:features.n] == tuple(DISPLAY).index("games")
        boosted = exact & (~game_rows[:, None] | literal)
        probabilities[boosted] = np.maximum(probabilities[boosted], .78)
        probabilities[~documentary] = 0
        pooled = choose_threshold(probabilities[ids[validation]], truth[validation])
        thresholds = {}
        for d, domain in enumerate(DISPLAY):
            subset = validation & (features.domains[ids] == d)
            thresholds[domain] = (
                choose_threshold(probabilities[ids[subset]], truth[subset])
                if subset.sum() >= 5 else pooled
            )
        cutoff = np.asarray([thresholds[row.domain] for row in objects])
        selected = probabilities >= cutoff[:, None]
        predictions[head] = [tuple(binarizer.classes_[keep]) for keep in selected]
        if head == "functions":
            confirmed_functions = [
                tuple(binarizer.classes_[keep & (exact_row | (row >= .65)) & (~game | exact_row | text_row)])
                for exact_row, row, keep, game, text_row in zip(exact, probabilities, selected, game_rows, literal)
            ]
        categories = []
        for i in ids[test]:
            row = features.objects[i]
            prior = sorted({pos for category in row.categories for pos in matches[row.domain, compact(category)]})
            categories.append((truth[prior].mean(axis=0) >= .5) if prior else np.zeros(truth.shape[1], bool))
        model_test = selected[ids[test]]
        missed = [dict(entity_id=features.objects[i].entity_id, expected=list(binarizer.classes_[expected == 1]),
                       predicted=list(binarizer.classes_[actual])) for i, expected, actual
                  in zip(ids[test], truth[test], model_test) if not np.array_equal(expected, actual)]
        reports[head] = {"threshold": thresholds, "validation": multi_metrics(
            truth[validation], selected[ids[validation]], binarizer.classes_
        ), "test": multi_metrics(truth[test], model_test, binarizer.classes_),
            "baseline": multi_metrics(truth[test], np.asarray(categories), binarizer.classes_), "test_errors": missed}
    reports["samples"] = dict(Counter(splits))
    return predictions, reports, confirmed_functions
