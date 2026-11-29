// Names for the API shapes the web app uses. Every one is derived from the
// generated schema; nothing here describes the API by hand.
import type { components } from "./schema";

type Schemas = components["schemas"];

export type RunEvent = Schemas["RunEvent"];
export type RunStatus = Schemas["RunStatus"];
export type RunSnapshot = Schemas["RunSnapshotResponse"];
export type CreateRunResponse = Schemas["CreateRunResponse"];
export type IntentChip = Schemas["IntentChip"];
export type OfferSummary = Schemas["OfferSummary"];
export type ProblemDetails = Schemas["ProblemDetails"];
export type RedactionType = Schemas["RedactionType"];
export type InputQuestion = Schemas["InputQuestion"];
export type VerifiedClaimOut = Schemas["VerifiedClaimOut"];
export type FieldEvidence = Schemas["FieldEvidence"];
export type PassageEvidence = Schemas["PassageEvidence"];
export type RankingEvidence = Schemas["RankingEvidence"];
export type SimulationEvidence = Schemas["SimulationEvidence"];
export type Evidence = FieldEvidence | PassageEvidence | RankingEvidence | SimulationEvidence;
export type QuestionAnswer = Schemas["QuestionAnswer"];
export type FollowUpOfferClaims = Schemas["FollowUpOfferClaims"];
export type QuestionList = Schemas["QuestionList"];
