# **MoBiKo relation annotation guideline**

A relation links two annotated entities in one sentence with one label from the vocabulary below: **subject RELATION object**, optionally with one relation property. 

Every relation becomes an edge in the MoBiKo knowledge graph, so a relation should state something the sentence actually asserts, in a form someone could query ("which papers relate elevation to species richness, and in which direction?").

* **What is annotated:** relations between entity spans in the same sentence, including relations whose argument is another relation (nesting).  
* **What is not:** facts that need several sentences, background knowledge the sentence does not state, hedged claims ("may", "might", "could"), and test statistics as spans.

## **Core principles**

1. **Read the relation as a sentence.** "subject RELATION object" must read true: *Diptera SUBSET\_OF insects*, not the reverse. When the sentence states it the other way round, swap the arguments.  
2. **Annotate what the sentence asserts, including negated claims.** A negated relation is annotated and marked with the property Negation. Never leave a relation out because it is negated, and never replace it with a different relation.  
3. **One label per statement.** If two labels seem to fit, take the more specific one (CORRELATES\_WITH over ASSOCIATED\_WITH when the paper reports a correlation; INCREASES\_WITH over AFFECTS when the direction is stated).  
4. **One property per relation.** See Relation properties.  
5. **Nesting.** An argument can be a relation in brackets when the claim is about that combination: *\[Culicidae abundance LOCATED\_IN warmer lakes\] GREATER\_THAN \[Culicidae abundance LOCATED\_IN cooler lakes\]*. Use it only when a flat relation would lose the meaning.  
6. **Every mention is its own entity.** Two mentions of the same words are two entities. Each entity has an id unique in its sentence (e1, e2, …), and relations name their arguments by id. 

## **Relation vocabulary**

### **Attributes, values and processes**

| Relation | Definition | Example | Notes |
| :---- | :---- | :---- | :---- |
| HAS\_PROPERTY | Links an entity or process to a qualitative attribute or characteristic it has. | lake HAS\_PROPERTY temperature; plants HAS\_PROPERTY medicinal | Qualities only. Numbers use HAS\_VALUE. |
| HAS\_VALUE | Links an entity, property or measurement to its explicitly stated numeric value: a count, measure, percentage or range. | abundance HAS\_VALUE 200; species HAS\_VALUE 28; elevation HAS\_VALUE 2456 m | The number is its own QUANTITATIVE\_PROPERTY span (agreed 3 Nov). |
| HAS\_ROLE | Links an entity to a functional, ecological or social role it fulfils. | mountain system HAS\_ROLE refuge; species HAS\_ROLE pollinator |  |
| HAS\_PROCESS | Links an entity or property to a process or change it undergoes or carries out. | species richness HAS\_PROCESS decrease; plants HAS\_PROCESS growth | Attaches a change (increase, decline, shift) to the quantity that changes. |
| PARTICIPATES\_IN | The subject takes part in a process, actively or passively. | common cranes PARTICIPATES\_IN migration | The entity that performs the action. |
| OBJECT\_OF | Links an entity to an action or process that acts on it: what is affected, moved, detected or changed. | seeds OBJECT\_OF dispersal; prey OBJECT\_OF predation | The object is a process noun, never a verb. The performer of the action takes PARTICIPATES\_IN. See Verbs as entities. |

### **Membership and parts**

| Relation | Definition | Example | Notes |
| :---- | :---- | :---- | :---- |
| SUBSET\_OF | Set, taxonomic, population or categorical inclusion. | Diptera SUBSET\_OF insects; endemic species SUBSET\_OF regional species | A species and a group of species: SUBSET\_OF. |
| PART\_OF | A physical, structural or compositional part–whole relation. | leaf PART\_OF plant; tributary PART\_OF river system | Only for a concrete part of a whole object. |

### **Space and time**

| Relation | Definition | Example | Notes |
| :---- | :---- | :---- | :---- |
| LOCATED\_IN | Places an entity within a geographic entity or spatial unit, or an organism, population, process or phenomenon within an ecological context. | Mont Blanc LOCATED\_IN European Alps; plants LOCATED\_IN high altitudes; fish LOCATED\_IN lake | Absence \= LOCATED\_IN \+ Negation. |
| OCCURS\_DURING | Links an event, process, state or phenomenon to a time period. | flowering OCCURS\_DURING spring |  |
| HAS\_ORIGIN | The geographic or conceptual starting point of a movement, lineage or process. | migration HAS\_ORIGIN Sahel |  |
| HAS\_DESTINATION | The end point of a movement or directed process. | migration HAS\_DESTINATION Denmark |  |
| HAS\_START | Where an event, process, period or range starts: start time, start point or lower bound. | migration HAS\_START April; elevational bands HAS\_START 250 m | Where a movement comes from: HAS\_ORIGIN. |
| HAS\_END | Where an event, process, period or range ends: end time, end point or upper bound. | migration HAS\_END May; elevational range HAS\_END 5104 m a.s.l. | Where a movement goes: HAS\_DESTINATION. |

### **Use and replacement**

| Relation | Definition | Example | Notes |
| :---- | :---- | :---- | :---- |
| USES | An organism, person or system uses another entity as a resource, substrate, habitat, food or for another purpose. | Aymara doctors USES medicinal plants; herbivores USES vegetation |  |
| REPLACES | One entity, state or land-cover type takes the place of another. | grassland REPLACES forest |  |

### **Effect and dependence**

| Relation | Definition | Example | Notes |
| :---- | :---- | :---- | :---- |
| CAUSES | The subject produces or brings about the object. | habitat loss CAUSES decline; predation CAUSES mortality | Only when the paper asserts causation. |
| AFFECTS | The subject influences the object, without necessarily asserting causation. | temperature AFFECTS abundance | Takes Negative\_polarity for a negative effect. |
| ENABLES | The subject facilitates or makes the object possible. | habitat complexity ENABLES coexistence |  |
| INTERACTS\_WITH | An interaction between two entities, variables, processes or drivers. | temperature INTERACTS\_WITH predator presence |  |

### **Co-variation and association**

| Relation | Definition | Example | Notes |
| :---- | :---- | :---- | :---- |
| CORRELATES\_WITH | An explicitly stated statistical correlation. | diversity CORRELATES\_WITH elevation | Negative correlation: Negative\_polarity. |
| INCREASES\_WITH | The subject increases as the object increases. | growth INCREASES\_WITH temperature; species richness INCREASES\_WITH habitat area |  |
| DECREASES\_WITH | The subject decreases as the object increases. | species richness DECREASES\_WITH elevation | Never INCREASES\_WITH \+ Negative\_polarity. |
| ASSOCIATED\_WITH | A general, non-specific association. | grassland ASSOCIATED\_WITH mountain system; vicariance ASSOCIATED\_WITH biogeographic barriers | Use only when no more specific relation fits. |
| INDICATES | An observation, finding or pattern points to, supports or is evidence for a conclusion or interpretation. | vegetation belts INDICATES precipitation; species richness pattern INDICATES energy richness hypothesis | Example to be reviewed. |

### **Comparison**

| Relation | Definition | Example | Notes |
| :---- | :---- | :---- | :---- |
| GREATER\_THAN | Compares two ordered values and asserts the first is greater. | \[Culicidae abundance LOCATED\_IN warmer lakes\] GREATER\_THAN \[Culicidae abundance LOCATED\_IN cooler lakes\] | Usually nested. |
| LESS\_THAN | Compares two ordered values and asserts the first is smaller. | \[fish abundance LOCATED\_IN acidic lakes\] LESS\_THAN \[fish abundance LOCATED\_IN neutral lakes\] | Usually nested. |
| SIMILAR\_TO | Two entities, properties, communities, patterns or processes are similar. | community SIMILAR\_TO community |  |
| SAME\_AS | Two entities, properties, communities, patterns or processes are identical. | colour SAME\_AS colour | Stronger than SIMILAR\_TO. |
| DIFFERS\_FROM | Two entities, properties, communities or processes differ. | community DIFFERS\_FROM community |  |

## **Relation properties**

Each relation has at most one property; most have none. 

| Property | Use when | Example sentence | Annotation |
| :---- | :---- | :---- | :---- |
| Negation | The sentence says the relation does **not** hold, including a result reported as not significant. | "Elevation did not affect beetle species richness" | Elevation AFFECTS species richness \+ Negation |
| Negation | Absence from a place. | "Odonata … are generally absent from the Sierra above 3000 m" | Odonata LOCATED\_IN Sierra \+ Negation |
| Negative\_polarity | The relation holds in the negative or inverse direction: a decrease, hindrance, negative association or response. | "Predator presence … negatively associated with daily numerical abundance" | Predator presence ASSOCIATED\_WITH numerical abundance \+ Negative\_polarity |
| Exclusive | The relation holds only for this argument: "only", "exclusively", "restricted to". | "the crested porcupine … was only detected in the Montane Forest" | crested porcupine LOCATED\_IN Montane Forest \+ Exclusive |
| Dominance | The relation holds for the predominant case: "mainly", "predominantly", "mostly", "dominated by". | "forests are dominated by conifers" (made-up example; replace with one from the corpus) | conifers LOCATED\_IN forests \+ Dominance |

### **Deciding between them**

* "did not change", "no effect", "absent", "without", "not significant" → **Negation**.  
* "negatively", "hinders", "reduces" on a relation with no direction of its own (AFFECTS, ASSOCIATED\_WITH, CORRELATES\_WITH) → **Negative\_polarity**.  
* A quantity that falls as another rises is **DECREASES\_WITH** with no property, never INCREASES\_WITH \+ Negative\_polarity.  
* A negated decrease ("did not decline") is **Negation**.  
* **Negative but not significant** is Negation: the relation is not established, whatever its direction.  
* The negation must apply to *this* relation. In "NPP was negatively related to soil C:N ratio, which was not the case in the other NPP components", NPP CORRELATES\_WITH soil C:N ratio is Negative\_polarity; the "not" is about the other components.  
* **Significance:** only significant vs not significant is recorded (not significant \= Negation). p-values and other statistics are not attached to claims; they stay in the sentence.  
* **Hedging** ("may", "might", "could", "is likely to", "potentially"): no triplet. Only facts are annotated, and there is no certainty property. "many endemic species may go extinct" → no triplet.

## **Entities and values**

### **HAS\_VALUE for numbers, HAS\_PROPERTY for qualities**

* abundance HAS\_VALUE 200; elevation HAS\_VALUE 2456 m.  
* The number is its own span, split from what it counts or measures: "28 species of wildlife" → species HAS\_VALUE 28; "2447 domestic species observations" → domestic species observations HAS\_VALUE 2447.  
* The unit stays with the number: "2456 m", "25%".  
* Test statistics (p, r, t, R², F, AIC) are not annotated.  
* plants HAS\_PROPERTY medicinal; correlation values HAS\_PROPERTY high.

### **One property mention per bearer**

When a sentence gives a property for several things, each thing gets its own property mention and its own value, even if the property word appears once or is only implied. Each mention has its own id.

*"Monduli forest reserve, … 2456 m; Marangu route near Mandara hut, … 2743 m"*

* e1 Monduli forest reserve HAS\_PROPERTY e2 elevation; e2 elevation HAS\_VALUE e3 2456 m  
* e4 Marangu route HAS\_PROPERTY e5 elevation; e5 elevation HAS\_VALUE e6 2743 m

With a single shared "elevation", nothing says which value belongs to which site.

## 

## **Hard cases**

### **Elliptic negation**

When a negated half of the sentence has no verb of its own, annotate the relation it implies and mark it Negation. Without it the graph keeps only the positive half.

*"rainfall influenced the sample success of shrews, but not rodents"*

* rainfall AFFECTS sample success (shrews)  
* rainfall AFFECTS sample success (rodents, implied) \+ Negation  
* shrews HAS\_PROPERTY sample success; rodents HAS\_PROPERTY sample success (implied)

The rodents get their own implied mention of "sample success". If both relations share one mention, the graph cannot tell which animal the Negation is about.

### **Pronouns**

When a pronoun ("they", "it", "these", "this", "them", "their", "its") refers to an entity in an **earlier** sentence, mark the pronoun as a span with its antecedent's type and annotate its relations inside the sentence. Coreference then moves the relations onto the antecedent; the pronoun never becomes a concept of its own.

*"They had direct effects on pollination and fruit traits" (they = the bats) → They AFFECTS pollination; They AFFECTS fruit traits*

A possessive works the same way: *"their abundance" → their HAS\_PROPERTY abundance*.

When the antecedent is in the **same** sentence, put the relation on the antecedent and do not mark the pronoun.

### **Verbs as entities**

A verb is never an entity, in any form: finite ("declined"), participle ("detected", "trapped") or an -ing form used as a verb ("suppressing"). Do not annotate "crested porcupine OBJECT\_OF detected" or "savanna PARTICIPATES\_IN declined", where the verb is a node. Nouns that name a process stay entities ("migration", "decline", "dispersal"), and so do participles inside a fixed term ("protected area"). Instead:

1. **A study action** (detected, trapped, caught, recorded, collected, sampled, monitored): annotate the fact it reports. "the crested porcupine was only detected in the Montane Forest" → crested porcupine LOCATED\_IN Montane Forest \+ Exclusive.  
2. **A change with a stated driver:** use the relation for the change. "richness declined with elevation" → richness DECREASES\_WITH elevation.  
3. **A change with no driver:** attach the change as a noun with HAS\_PROCESS. The noun is an implied entity when the sentence has only the verb. "animals declined" → animals HAS\_PROCESS decline (implied).

OBJECT\_OF and PARTICIPATES\_IN take a process noun as their object ("seeds OBJECT\_OF dispersal", "common cranes PARTICIPATES\_IN migration"), never a verb.

## Relation validity

### AFFECTS

AFFECTS links anything that influences something to what it influences. The subject can be a process, a property or an entity; the object can be an entity, a property or a process. The subject is always the influence.

* temperature AFFECTS abundance (property → property)  
* Elevation AFFECTS species richness (property → property)  
* "Prolonged drought conditions reduce insect emergence" → drought conditions AFFECTS insect emergence \+ Negative\_polarity  
* "The heavy rainfall saturates the soil profile" → heavy rainfall AFFECTS soil profile

Prefer a more specific relation when the sentence gives one: CAUSES when the paper asserts causation, INCREASES\_WITH or DECREASES\_WITH when it states the direction of co-variation.

### LOCATED\_IN

LOCATED\_IN places something in a place or ecological context. The subject can be an entity, a population, a process or phenomenon, or a property measured in that place. The object is the place or context: a spatial or abiotic entity, a habitat, an elevation zone.

* Mont Blanc LOCATED\_IN European Alps (entity)  
* pollination LOCATED\_IN alpine meadows (process)  
* \[Culicidae abundance LOCATED\_IN warmer lakes\] GREATER\_THAN \[Culicidae abundance LOCATED\_IN cooler lakes\] (property measured in a place)

Do not use LOCATED\_IN for containment that is not spatial: taxonomic or set membership is SUBSET\_OF, a part of a whole is PART\_OF. When the sentence states an effect on a place rather than a location ("rainfall saturates the soil profile"), use AFFECTS.

### HAS\_PROPERTY

**Rule: HAS\_PROPERTY Validity Constraints** The HAS\_PROPERTY relation is only valid when all of the following conditions are met:

1. The subject span is an ENTITY or PROCESS (never a CONCEPT).  
2. The object span is a PROPERTY (never a CONCEPT, ENTITY, or PROCESS).  
3. The domain pairing is semantically and schema-compatible (e.g., SPATIAL\_ENTITY cannot hold ANTHROPOGENIC\_PROPERTY; BIOTIC\_ENTITY cannot hold CONCEPT).  
4. The sentence explicitly states that the subject possesses, exhibits, or measures the property, rather than merely correlating with it, responding to it, or being described by an abstract theoretical construct. If any condition fails, do not annotate HAS\_PROPERTY: use the relation the sentence states (for example CORRELATES\_WITH), or no triplet.

**Decision test:** Does the subject span represent an ENTITY or PROCESS (not CONCEPT)? Does the object span represent a PROPERTY (not CONCEPT/ENTITY/PROCESS)? Is the domain pairing logically compatible per schema rules (e.g., SPATIAL\_ENTITY cannot hold ANTHROPOGENIC\_PROPERTY)? Does the sentence explicitly state that the subject possesses or measures the property, rather than merely correlating with it or being described by an abstract concept? → If all conditions are met, HAS\_PROPERTY is valid; otherwise, no HAS\_PROPERTY.

**Example (paraphrased):** The alpine meadows display high soil moisture content during spring melt. → \[alpine meadows\] HAS\_PROPERTY \[high soil moisture content\] → HAS\_PROPERTY

