# MoBiKo – Guidance for Span Labelling

The workflow consists of two steps: **(1) identifying a span** and **(2) labelling it**.

---

## Preliminary Comments

- Before identifying and labeling spans, make sure the sentence contains relevant information about mountain biodiversity, i.e. contents that tell something about mountain species and ecosystems, their status, trends, drivers, about their conservation, protection, restoration, and management as well as about the ecosystem services or the nature’s contributions to people they support or deliver.  
    
- Ignore sentences consisting of:  
    
  - Information about **methods and analyses** (e.g. *The analysis was run using the R packages igraph (Csardi and Nepusz 2006\) and gplots (Warnes et al 2019); PCR amplification of the DNA (MrDNA, Inc., Houston, Texas) used the 16S rRNA gene V4 variable region PCR primers 515 and 806*), including about sampling designs and protocols (*Eighty 1 m  1 m quadrats were placed and photographed along the transects on striped periglacial patterned ground*), unless this information specifies the location of the study.  
  - **General statements**, not specific for a particular study and not bringing new/important information (e.g. *Assessing biodiversity loss and species extinction is necessary to warn society and raise awareness of the impacts of ongoing climate change*).  
  - Statements that bring no new information and only refer to already published studies  
  - **Hypotheses**.


- Ignore spans that are only methods-related in any sentence (e.g. linear regression, binomial distribution, PCR analysis, etc.).  
- If the sentence contains facts/results of the analysis AND the method parts (i.e., which tools were used or details of the analysis process, methods, etc) \--- label the factual/result part and ignore the method.

---

## Step 1: Identifying Spans

An entity corresponds to a noun phrase (\[mountain biodiversity\], \[habitat quality\], \[species richness\], \[biome affiliation\]) without any function words (articles: “**the** province”, prepositions: “province **of** Parinacota”, conjunctions: “trees **and** mountains”).

**NOTE**: these fixes can be done automatically (removal of articles and replacing prepositions with relations). If the span is annotated with a preposition (“centers of species richness”), we leave it as it is: it will be split in the graph into “centers” → “species richness”. 

### Adjectives

It is recommended to annotate an adjective as its own span, separate from its head noun, and to connect the two with a HAS\_PROPERTY relation:  
“tall trees” → \[tall\], \[trees\]; **trees** HAS\_PROPERTY tall

Participles that modify a noun are treated the same way. Depending on what they say, they are processes (“**disappearing** birds” → **birds** HAS\_PROCESS disappearing) or properties (“**degraded** habitats” → **habitats** HAS\_PROPERTY degraded). A verb in a tense form is not: see “Verbs as entities” in the relation guideline.

Keep the adjective inside the noun's span only when separating them changes the meaning, i.e. when the phrase is a fixed domain term (\[relict species\], \[mixed broadleaf forest\]). Test: would a biodiversity glossary list this exact phrase as one term? Do not annotate the same words twice: an adjective kept inside a span is not also annotated on its own.

### Ordinals

Ordinals (first, second, last, …) are adjectives too. Annotate each as its own QUANTITATIVE_PROPERTY span; do not drop it:  
“first occurrence” → \[first\], \[occurrence\]; **occurrence** HAS\_PROPERTY first

### Coordinations (AND/OR)

Always unroll coordinations: every conjunct gets its own spans and its own relations.

Several adjectives, one noun:  
“Green and tall trees” → \[green\], \[tall\], \[trees\]  
**trees** HAS\_PROPERTY green  
**trees** HAS\_PROPERTY tall

One modifier, several nouns:  
“Disappearing birds and insects” → \[disappearing\], \[birds\], \[insects\]  
**birds** HAS\_PROCESS disappearing  
**insects** HAS\_PROCESS disappearing

Fixed terms that share a word: repeat the shared word in each span:  
“antibacterial and antifungal properties” → \[antibacterial properties\], \[antifungal properties\]

### Pronouns

Pronouns are annotated too ("they", "it", "these", "this", "them", "their", "its"), when they refer to an entity in an **earlier** sentence. The pronoun span takes the entity type of its antecedent, and its relations inside the sentence are annotated as usual. Coreference then moves the relations onto the antecedent.  
“They had direct effects on pollination” (they = the bats) → \[They\] `BIOTIC_ENTITY`; **They** AFFECTS pollination  
“their abundance” (their = the bats) → \[their\] `BIOTIC_ENTITY`, \[abundance\]; **their** HAS\_PROPERTY abundance

When the antecedent is in the **same** sentence, do not mark the pronoun: put the relation on the antecedent. See “Pronouns” in the relation guideline.

### Every entity takes part in a relation

Every annotated entity must be linked to at least one relation. An entity with no relation is likely a false positive: remove it.

---

## Step 2: Labelling Spans

Labeling follows a classification consisting of two logical layers:

- **Ontological role:** entity; process; property; concept  
- **Domain:** abiotic; biotic; anthropogenic; spatial; temporal; quantitative; qualitative

Except for concepts, which are not associated with a domain, all other ontological roles are systematically associated with a domain.

### Definitions

#### Ontological Roles

| Label | Definition |
| :---- | :---- |
| **Entity** | Aggregation or assemblage of entities functioning as a unit, OR something that exists as itself — an individual object or component of the environment. |
| **Process** | Change in the environment; a noun, or a participle that modifies a noun (“**disappearing** birds”), referring to a change, event, or action unfolding over time. A verb in a tense form (“declined”, “is increasing”, “will decline”) is never an entity: see “Verbs as entities” in the relation guideline. *Q: Is this something that happens?* |
| **Property** | State, measurement, or characteristic. *Q: Is this something that something has?* |
| **Concept** | Abstract or theoretical construct used in analysis or discourse (e.g. climate, conservation status, resilience, scenario, vulnerability, link, trend, ecosystem service). |

#### Domains

| Label | Definition |
| :---- | :---- |
| **Abiotic** | Refers to any ecosystem factor, attribute, component, or constituent that is devoid of life; without life. |
| **Biotic** | Refers to any living factor, attribute, component, or constituent; with life. |
| **Anthropogenic** | Caused or related to humans or their activities. |
| **Spatial** | Related to space. |
| **Temporal** | Related to time. |
| **Quantitative** | Something you can count: how much, how many, few, many, numerous, first, last, second, etc. |
| **Qualitative** | The kind (e.g. big, bright, etc.) — involving quality or kind or feature (not related to time, space or counting or humans or purely biotic/abiotic properties, e.g., “antibacterial”, “parasitic”. |

---

## Handling Difficult or Ambiguous Cases

### 1\. Properties — Look at what the property belongs to

Use the **modified noun** to make a decision.

**Example: *density***

- **population** density → `BIOTIC_PROPERTY`  
- **soil** density → `ABIOTIC_PROPERTY`

**Example: *distribution***

- **species** distribution → `BIOTIC_PROPERTY`  
- **temperature** distribution → `ABIOTIC_PROPERTY`  
- **normal** distribution → not annotated (a statistical term, see “Quantitative Property”)

**Example: *quality***

- **habitat** quality → `SPATIAL_PROPERTY or BIOTIC_PROPERTY`

**Common ecological measurement terms and system-level ecological** are almost always properties (property type depends on the entity):

- abundance  
- biomass  
- richness  
- productivity  
- stability  
- structure

### 2\. Conjunctions and Disjunctions (AND/OR)

When multiple properties, entities, or processes are connected with AND/OR, unroll them into separate spans, as Step 1 ("Coordinations") shows.

**Example: *Antibacterial and antifungal properties***

- Antibacterial properties → `BIOTIC_PROPERTY`  
- Antifungal properties → `BIOTIC_PROPERTY`

---

### 3\. Ontological Role Differs by Context

**Example: *rainfall***

- *Heavy **rainfall** caused erosion* → `ABIOTIC_PROCESS`  
- *…receives 100 mm of **rainfall*** → `ABIOTIC_ENTITY`

---

### 4\. Species and Taxonomic Groups

#### 4.1 Taxonomic groups used generically → biotic collective entities

*We failed to detect large and medium size **canids** and **felids***

- canids → `BIOTIC_ENTITY`  
- felids → `BIOTIC_ENTITY`

*Mountains are key features of the Earth's surface and host a substantial proportion of the world's **species***.

- species → `BIOTIC_ENTITY`

*Specifically, we analyse how erosion, relief, soil and climate relate to the geographical distribution of terrestrial **tetrapods**, which include **amphibians**, **birds** and **mammals**.*

- tetrapods → `BIOTIC_ENTITY`  
- amphibians → `BIOTIC_ENTITY`  
- birds → `BIOTIC_ENTITY`  
- mammals → `BIOTIC_ENTITY`

*Over millions of years, these processes generally lead to a concentration of **species** at low to middle elevations…*

- species → `BIOTIC_ENTITY` (generic use of the term)

*Many **species** go extinct, in particular those that are ecological specialists or confined to particular montane habitats.*

- species → `BIOTIC_ENTITY` (generic use of the term)

*While our work confirms prior findings that **predator presence** drives strong reductions in **insect emergence**…*

- predator → `BIOTIC_ENTITY` (generic use of the term)  
- insect → `BIOTIC_ENTITY` (generic use of the term)

*The vast majority (96.6%) of **insects** collected from emergence traps…*

- insects → `BIOTIC_ENTITY` (generic use of the term)

#### 4.2 Taxonomic names → biotic entities

- Vulpes vulpes → `BIOTIC_ENTITY`

#### 4.3 Taxonomic groups that can be enumerated individually → biotic entities

*We also recorded a number of large **mammals** that are rare in the region.*

- mammals → `BIOTIC_ENTITY` ("a number of" helps decide)

*We recorded several threatened and endemic **species**.*

- species → `BIOTIC_ENTITY` ("several" helps decide)

*We recorded at least 46 ground-dwelling **mammal** and **bird species**.*

- mammal → `BIOTIC_ENTITY` (bound number of individually identifiable)  
- bird species → `BIOTIC_ENTITY` (same reasoning)

*The formation of mountains drastically transforms previously homogenous landscapes, often characterized by having mature soils, low erosion rates, old **relict species** and low speciation rates.*

- relict species → `BIOTIC_ENTITY` (limited, enumerable set)

*…facilitate the establishment of immigrant lineages from surrounding lowlands (for example, **flying birds** or **bats** and the seeds they carry)…*

- flying birds → `BIOTIC_ENTITY` (subset of birds that could be listed)

*The vast majority (96.6%) of insects collected from emergence traps were Diptera (**flies**).*

- flies → `BIOTIC_ENTITY` (clarified by Diptera)

*Following the IPBES framework, each abstract was tagged for information on biodiversity (5 species groups)*

- species → `BIOTIC_ENTITY` (enumeration: 5 groups of given species)

*We developed a novel conservation index (CI) to prioritize areas and populations of an endangered mountain **tree species** that need protection…*

- species → `BIOTIC_ENTITY` (one unique species)

*Prioritizing protected areas… to conserve **species at risk** of extinction.*

- species → `BIOTIC_ENTITY` (specific set of species)

---

### 5\. Spatial vs. Abiotic Entity

The key question: **can you point to this on a map?**

- **Mountain glaciers** → `ABIOTIC_ENTITY` (cannot be located on a map as a distinct place)  
- **Aletsch glaciers** → `SPATIAL_ENTITY` (can be identified and located on a map)

SPATIAL_ENTITY always gets ABIOTIC_ENTITY type by default (as a subset of ABIOTIC). SPATIAL is labeled only if the entity can be located on a map.

---

### 9\. Polysemic Terms (context-dependent categories)

#### *Biodiversity*

| Context | Label |
| :---- | :---- |
| *…safeguard their inhabitants, their ecosystems, their **biodiversity**, and the livelihoods they support* | `BIOTIC_ENTITY` |
| *…tepuis are table-top mountains with elevations above 1000 m and high **biodiversity** and endemism levels* | `BIOTIC_PROPERTY` |

#### *Human wellbeing*

| Context | Label |
| :---- | :---- |
| *…to assess and compare the contents of 631 abstracts on the interactions among biodiversity, ecosystem services, **human wellbeing**, and drivers of change…* | `ANTHROPOGENIC_PROPERTY` |

#### *Mountain / montane / alpine*

| Term | Context | Label |
| :---- | :---- | :---- |
| mountain | *…using the find function and the keywords "mountain," "montane," and "alpine"…* | `ABIOTIC_ENTITY` |
| mountains | *Mountains are facing growing environmental, social, and economic challenges* | `ABIOTIC_ENTITY` |
| montane, alpine | *…using the find function and the keywords "mountain," "montane," and "alpine"…* | `ABIOTIC_PROPERTY` |
| mountain | *…prioritize areas and populations of endangered **mountain** tree species…* | `ABIOTIC_PROPERTY (not labeled separately if not split)` |
| alpine | Biotic modifier | `BIOTIC_PROPERTY` |

#### *Elevation*

| Context | Label |
| :---- | :---- |
| *…we assessed the effect of **elevation** on dung beetle assemblage structure…* | `SPATIAL_PROPERTY` |

#### *Area*

| Context | Label |
| :---- | :---- |
| *…populations located in rugged **areas*** | `ABIOTIC_ENTITY` |
| Used as a measure | `SPATIAL_PROPERTY` |

#### *Geology*

| Context | Label |
| :---- | :---- |
| *The **geology** of the Alps has changed over the centuries.* | `ABIOTIC_PROPERTY` |
| *In **geology**, bird breeding behaviors are not studied systematically* | `CONCEPT` |

#### *Grazing*

| Context | Label |
| :---- | :---- |
| *Grazing by livestock is causing land degradation* | `BIOTIC_PROCESS` |
| *Wildlife grazing has increased over the last decades, causing land degradation* | `BIOTIC_PROCESS` |

---

### 10\. Typical Difficult Cases

#### Case A

*We investigated patterns of speciation and micro-endemism from modeled past, present, and future distributions in six clades of **southern African bats** from three families (**Rhinolophidae, Cistugidae, and Vespertilionidae**) having different **crown ages** (Pleistocene to Miocene) and **biome affiliations** (temperate to arid).*

| Span | Label |
| :---- | :---- |
| southern African bats | `BIOTIC_ENTITY` (specific bats that can be listed) |
| Rhinolophidae, Cistugidae, Vespertilionidae | `BIOTIC_ENTITY` |
| crown ages | `BIOTIC_PROPERTY` |
| biome affiliations | `BIOTIC_PROPERTY` |

> **Note if we split into sub-nodes:** in the context of “southern African bats"- → “southern African" is `SPATIAL_PROPERTY` of the BIOTIC_ENTITY “bats”.   
> “Europear bee-eaters” \---\> european is not a SPATIAL_PROPERTY of the “bee-eater” but a part of the name (check by taxonomy verification). 

#### Case B

*In **horseshoe bats** (Rhinolophidae), both the **western** and **eastern "arms" of the Escarpment** have facilitated **dispersals** from the **Afrotropics** into **southern Africa**.*

| Span | Label |
| :---- | :---- |
| horseshoe bats | `BIOTIC_ENTITY` |
| western and eastern "arms" of the Escarpment | `SPATIAL_ENTITY` |
| dispersals | `BIOTIC_PROCESS` |
| Afrotropics | `SPATIAL_ENTITY` |
| southern Africa | `SPATIAL_ENTITY` |

#### Case C

*While our work confirms prior findings that **predator presence** drives strong reductions in **insect emergence**…*

| Span | Label |
| :---- | :---- |
| predator | `BIOTIC_ENTITY` (generic use) |
| insect | `BIOTIC_ENTITY` (generic use) |
| presence | `BIOTIC_PROPERTY` |
| emergence | `BIOTIC_PROCESS` |

---

## General Tiebreaker Rule

> **When unsure, choose the category describing the primary referent of the term in the sentence.**

### Spatial vs. Abiotic Entity

The key distinction lies in whether the span denotes a physical landform/environmental component or a named/operational geographic extent.

- **Abiotic Entity:** Physical landforms, geological features, or environmental components that exist as material parts of the landscape (e.g., mountains, mountain ranges, lakes, soil, rock, glaciers).  
- **Spatial Entity:** Named geographic regions, administrative boundaries, or operational spatial extents used as reference frames, mapping units, or analytical boundaries (e.g., the Sierra Nevada range, the Alps, protected area boundaries, study regions). These are classified as `SPATIAL_ENTITY`.

**Decision test:** Is the span denoting a physical landform, geological feature, or environmental component? → ABIOTIC_ENTITY. Is the span denoting a named geographic region, administrative boundary, or operational spatial extent used as a reference frame or mapping unit? → SPATIAL_ENTITY.

**Example (paraphrased):** Steep \[mountain slopes\] accelerate soil erosion and nutrient runoff. → ABIOTIC_ENTITY

### Quantitative Property

Ignore statistical/methodological metrics. Spans that merely indicate statistical significance (e.g., 'p-value', 'model fit') are methodological outputs, not ecological properties. 

**Decision test:** Is the span a statistical/methodological term (e.g., p-value, confidence interval, model fit)? → IGNORE. Does the span name a measurable ecological, biological, or environmental attribute that can be quantified (e.g., temperature, abundance, richness, elevation)? → LABEL as the appropriate PROPERTY (e.g., ABIOTIC_PROPERTY, BIOTIC_PROPERTY, SPATIAL_PROPERTY).

**Example (paraphrased):** "Field teams recorded \[canopy density\] across the plots, noting \[several\] rare species." → \[canopy density\]: SPATIAL_PROPERTY

### Values

Split a number from what it counts. 

The counted or measured thing is its own span; the number is a QUANTITATIVE_PROPERTY span; HAS\_VALUE links them.

"28 species" → species HAS\_VALUE 28, not one span "28 species".  
"2447 domestic species observations" → domestic species observations HAS\_VALUE 2447\.

### Qualitative Property vs. Concept

When a span appears to describe a quality, type, or status, verify whether it is a direct characteristic of the entity or an abstract construct.

- **QUALITATIVE_PROPERTY**: Describes a direct, observable, or definable state, kind, or characteristic of the specific entity itself. It answers 'what kind of X is it?' or 'what state is X in?' and can be directly predicated of the entity.  
- **CONCEPT**: Describes an abstract, theoretical, systemic, or methodological construct used in analysis, discourse, or frameworks. These represent higher-level categories, statuses, roles, trends, or data types that cannot be directly measured as a state of the entity. Examples include conservation status, ecological role, assumption, trend, scenario, and methodological terms.

**Decision Test:**

- Can the span be directly observed or measured as a state/characteristic of the specific entity it modifies? → QUALITATIVE_PROPERTY  
- Is the span an abstract, theoretical, systemic, or methodological construct used in analysis, discourse, or frameworks? → CONCEPT

**Decision test:** Can the span be directly observed or measured as a state/characteristic of the specific entity it modifies? → QUALITATIVE_PROPERTY; Is the span an abstract, theoretical, systemic, or methodological construct used in analysis, discourse, or frameworks? → CONCEPT

**Example (paraphrased):** "The policy framework assigns the reserve a \[complete protection status\], treating it as an abstract governance construct rather than a direct physical attribute." → CONCEPT

### BIOTIC_PROCESS → CONCEPT

When terms such as response, dynamics, interaction, occurrence, trend, or pattern refer to statistical findings, theoretical models, analytical constructs, or observational records rather than direct, observable biological actions or events performed by organisms, label them as CONCEPT.

**Decision test:** Does the span refer to a direct, observable biological action or event performed by organisms? → BIOTIC_PROCESS. Does the span refer to a statistical trend, theoretical model, analytical construct, or observational record derived from data or discourse? → CONCEPT.

**Example (paraphrased):** The statistical model revealed a significant \[negative response\] of the alpine flora to warming, indicating that thermal tolerance limits their upward migration. → \[negative response\] → CONCEPT

### ANTHROPOGENIC_ENTITY → CONCEPT

**Human-Made vs. Abstract Constructs** When a span is human-related, determine whether it refers to a physical object or an abstract construct. Human-made does not automatically make a span an ANTHROPOGENIC_ENTITY. Abstract ideas, theoretical frameworks, policies, agreements, and cognitive acts are CONCEPTs, regardless of their human origin.

**Decision test:** Can you physically point to or hold the span as a single tangible object or infrastructure? → ANTHROPOGENIC_ENTITY. Does it refer to an abstract idea, theoretical framework, policy, agreement, or cognitive act? → CONCEPT.

**Example (paraphrased):** The implementation of the \[adaptive management framework\] improved habitat connectivity. → CONCEPT  
