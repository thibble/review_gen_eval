# PeerRead Dataset Samples

This document contains human-readable samples from the PeerRead dataset to illustrate the data format and content quality.

---

## Sample 1: ICLR 2017 (Accepted Paper with Reviews)

### Paper Metadata

| Field | Value |
|-------|-------|
| **ID** | 304 |
| **Title** | Making Neural Programming Architectures Generalize via Recursion |
| **Authors** | Jonathon Cai, Richard Shin, Dawn Song |
| **Conference** | ICLR 2017 |
| **Decision** | ✅ Accepted |

### Abstract

> Empirically, neural networks that attempt to learn programs from data have exhibited poor generalizability. Moreover, it has traditionally been difficult to reason about the behavior of these models beyond a certain level of input complexity. In order to address these issues, we propose augmenting neural architectures with a key abstraction: recursion. As an application, we implement recursion in the Neural Programmer-Interpreter framework on four tasks: grade-school addition, bubble sort, topological sort, and quicksort. We demonstrate superior generalizability and interpretability with small amounts of training data. Recursion divides the problem into smaller pieces and drastically reduces the domain of each neural network component, making it tractable to prove guarantees about the overall system's behavior. Our experience suggests that in order for neural architectures to robustly learn program semantics, it is necessary to incorporate a concept like recursion.

### Reviews

#### Review 1: "A demonstration that NPI can learn to solve Tower of Hanoi!"
- **Recommendation:** 8/10
- **Confidence:** 4/5
- **Originality:** 4/5

> This paper argues that being able to handle recursion is very important for neural programming architectures — that handling recursion allows for strong generalization to out of domain test cases and learning from smaller amounts of training data. Most of the paper is a riff on the Reed & de Freitas paper on Neural Programmer Interpreters from ICLR 2016 which learns from program traces — this paper trains NPI models on traces that have recursive calls. The authors show how to verify correctness by evaluating the learned program on only a small set of base cases and reduction rules and impressively, show that the NPI architecture is able to perfectly infer Bubblesort and the Tower of Hanoi problems.
>
> What I like is that the idea is super simple and as the authors even mention, the only change is to the execution traces that the training pipeline gets to see. I'm actually not sure what the right take-away is — does this mean that we have effectively solved the neural programming problem when the execution traces are available? (and was the problem too easy to begin with?). For example, a larger input domain (as one of the reviewers also mentions) is MNIST digits and we can imagine a problem where the NPI must infer how to sort MNIST digits from highest to lowest. In this setting, having execution traces would effectively decouple the problem of recognizing the digits from that of inferring the program logic — and so the problem would be no harder than learning to recognize MNIST digits and learning to bubble sort from symbols. What is a problem where we have access to execution traces but cannot infer it using the proposed method?

#### Review 2: "Nifty extension to make NPI more practical"
- **Recommendation:** 8/10
- **Confidence:** 3/5

> This is a very interesting and fairly easy to read paper. The authors present a small, yet nifty approach to make Neural Programming Interpreters significantly more powerful. By allowing recursion, NPI generalizes better from fewer execution traces. It's an interesting example of how a small but non-trivial extension can make a machine learning method significantly more practical.
>
> I also appreciate that the same notation was used in this paper and the original Deepmind paper. As a non-expert on this topic, it was easy to read the original paper in tandem.
>
> My one point of critique is that the generalization proves are a bit vague. For the numerical examples in the paper, you can iterate over all possible execution paths until the next recursive call. However, how would this approach generalize a continuous input space (e.g. the 3D car example in the original paper). It seems that a prove of generalization will still be intractable in the continuous case?
>
> Are you planning on releasing the source code?

#### Review 3: "Greatly improved training and analysis of NPI"
- **Recommendation:** 9/10
- **Confidence:** 5/5
- **Originality:** 2/5
- **Soundness:** 2/5
- **Clarity:** 3/5
- **Comparison:** 2/5

> This paper improves significantly upon the original NPI work, showing that the model generalizes far better when trained on traces in recursive form. The authors show better sample complexity and generalization results for addition and bubblesort programs, and add two new and more interesting tasks - topological sort and quicksort (added based on reviewer discussion). Furthermore, they actually *prove* that the algorithms learned by the model generalize perfectly, which to my knowledge is the first time this has been done in neural program induction.

#### Meta Review (Area Chair)

> This paper improves significantly upon the original NPI work, showing that the model generalizes far better when trained on traces in recursive form. The authors show better sample complexity and generalization results for addition and bubblesort programs, and add two new and more interesting tasks - topological sort and quicksort (added based on reviewer discussion). Furthermore, they actually *prove* that the algorithms learned by the model generalize perfectly, which to my knowledge is the first time this has been done in neural program induction.

#### Committee Decision

> The reviewers were very favourable, and the paper is on a highly-relevant topic and explores a useful practical trick.

---

## Sample 2: ACL 2017 (Paper with Detailed Aspect Ratings)

### Paper Metadata

| Field | Value |
|-------|-------|
| **ID** | 104 |
| **Title** | Bridge Text and Knowledge by Learning Multi-Prototype Entity Mention Embedding |
| **Decision** | (mixed reviews) |

### Abstract

> Integrating text and knowledge into a unified semantic space has attracted significant research interests recently. However, the ambiguity in the common space remains a challenge, namely that the same mention phrase usually refers to various entities. In this paper, to deal with the ambiguity of entity mentions, we propose a novel Multi-Prototype Mention Embedding model, which learns multiple sense embeddings for each mention by jointly modeling words from textual contexts and entities derived from a knowledge base. In addition, we further design an efficient language model based approach to disambiguate each mention to a specific sense. In experiments, both qualitative and quantitative analysis demonstrate the high quality of the word, entity and multi-prototype mention embeddings. Using entity linking as a study case, we apply our disambiguation method as well as the multi-prototype mention embeddings on the benchmark dataset, and achieve state-of-the-art performance.

### Reviews

#### Review 1
| Aspect | Score |
|--------|-------|
| Impact | 3 |
| Substance | 4 |
| Appropriateness | 5 |
| Meaningful Comparison | 2 |
| Soundness | 4 |
| Originality | 3 |
| Clarity | 3 |
| Recommendation | 3 |
| Confidence | 3 |
| Presentation | Poster |

**Strengths:**
> - Outperforms ALIGN in supervised entity linking task which suggests that the proposed framework improves representations of text and knowledge that are learned jointly.
> - Direct comparison with closely related approach using very similar input data.
> - Analysis of the smoothing parameter provides useful analysis since impact of popularity is a persistent issue in entity linking.

**Weaknesses:**
> - Comparison with ALIGN could be better. ALIGN used content window size 10 vs this paper's 5, vector dimension of 500 vs this paper's 200. Also its not clear to me whether N(e_j) includes only entities that link to e_j. The graph is directed and consists of wikipedia outlinks, but is adjacency defined as it would be for an undirected graph? For ALIGN, the context of an entity is the set of entities that link to that entity. If N(e_j) is different, we cannot tell how much impact this change has on the learned vectors, and this could contribute to the difference in scores on the entity similarity task.
> - It is sometimes difficult to follow whether "mention" means a string type, or a particular mention in a particular document. The phrase "mention embedding" is used, but it appears that embeddings are only learned for mention senses.
> - It is difficult to determine the impact of sense disambiguation order without comparison to other unsupervised entity linking methods.

#### Review 2
| Aspect | Score |
|--------|-------|
| Impact | 3 |
| Substance | 4 |
| Appropriateness | 5 |
| Meaningful Comparison | 2 |
| Soundness | 4 |
| Originality | 3 |
| Clarity | 3 |
| Recommendation | 4 |
| Confidence | 4 |
| Presentation | Poster |

> This paper addresses the problem of disambiguating/linking textual entity mentions into a given background knowledge base (in this case, English Wikipedia). (Its title and introduction are a little overblown/misleading, since there is a lot more to bridging text and knowledge than the EDL task, but EDL is a core part of the overall task nonetheless.) The method is to perform this bridging via an intermediate layer of representation, namely mention senses, thus following two steps: (1) mention to mention sense, and (2) mention sense to entity. Various embedding representations are learned for the words, the mention senses, and the entities, which are then jointly trained to maximize a single overall objective function that maximizes all three types of embedding equally.
>
> On a positive note: I really liked the idea of the smoothing parameter in Section 6.4.2.
>
> Post-response: I have read the authors' responses. I am not really satisfied with their reply about the KBP evaluation not being relevant, but that they are interested in the goodness of the embeddings instead. In fact, the only way to evaluate such 'goodness' is through an application. No-one really cares how conceptually elegant an embedding is, the question is: does it perform better?

#### Review 3
| Aspect | Score |
|--------|-------|
| Impact | 3 |
| Substance | 4 |
| Appropriateness | 4 |
| Meaningful Comparison | 2 |
| Soundness | 4 |
| Originality | 3 |
| Clarity | 3 |
| Recommendation | 4 |
| Confidence | 4 |
| Presentation | Oral |

**Strengths:**
> Good ideas, simple neural learning, interesting performance (although not striking) and finally large set of applications.

**Weaknesses:**
> Amount of novel content. Clarity in some sections.
>
> The weaker points of the paper are:
> - The prose is not always clear. I found Section 3 not as clear. Some details of Figure 2 are not explained and the terminology is somehow redundant: for example, why do you refer to the dictionary of mentions? or the dictionary of entity-mention pairs? are these different from text anchors and types for annotated text anchors?
> - The paper is quite close in nature to Yamada et al., 2016) and the authors should at least outline the differences.

---

## Sample 3: arXiv Paper (No Reviews)

### Paper Metadata

| Field | Value |
|-------|-------|
| **ID** | 0804.2155 |
| **Title** | From Qualitative to Quantitative Proofs of Security Properties Using First-Order Conditional Logic |
| **Authors** | Joseph Y. Halpern |
| **Venue** | AAAI |
| **Subjects** | cs.CR, cs.AI, cs.LO |
| **Version** | v1 |
| **Submission Date** | 14-Apr-2008 |
| **Decision** | ✅ Accepted |

### Abstract

> A first-order conditional logic is considered, with semantics given by a variant of epsilon-semantics, where p -> q means that Pr(q | p) approaches 1 super-polynomially --faster than any inverse polynomial. This type of convergence is needed for reasoning about security protocols. A complete axiomatization is provided for this semantics, and it is shown how a qualitative proof of the correctness of a security protocol can be automatically converted to a quantitative proof appropriate for reasoning about concrete security.

### Version History

| Version | Date | Link |
|---------|------|------|
| v1 | Mon, 14 Apr 2008 12:06:04 GMT (34kb) | http://arxiv.org/abs/0804.2155v1 |

*Note: arXiv papers in PeerRead do not contain peer reviews. They are used for accept/reject prediction tasks based on paper content alone.*

---

## Data Quality Notes

### Review Completeness
- **ICLR 2017**: Most complete review data with discussions, author responses, and meta-reviews
- **ACL 2017**: Comprehensive aspect ratings (originality, clarity, etc.) with detailed comments
- **arXiv**: No reviews available (used for different prediction tasks)

### Common Issues
1. Some reviews have empty `comments` fields
2. Rating scales vary by venue (1-5 vs 1-10)
3. `IS_META_REVIEW` field sometimes appears as both `IS_META_REVIEW` and `is_meta_review`
4. Author field can be string or list depending on venue

### Useful Subsets
- **For review generation**: ICLR 2017 (richest review text)
- **For aspect prediction**: ACL 2017 (annotated aspects)
- **For accept/reject prediction**: All datasets
- **For paper understanding**: Parsed PDFs with sections

