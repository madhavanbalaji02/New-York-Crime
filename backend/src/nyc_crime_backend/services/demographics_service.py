"""Victim and suspect profiles for the Analytics page, from complaint_demographics.

Every complaint has one row per role, so each role's shares are of the same total. "Unknown"
and "Other or not recorded" are returned like any other group, never dropped: a third to a
half of suspect details are missing, and hiding that would make the known groups look like
the whole picture.
"""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.models.existing import complaint_demographics as cd
from nyc_crime_backend.schemas.analytics import DemographicsResponse, RoleProfile, Share

# Age groups in age order, not by size; unknown last.
AGE_ORDER = ["<18", "18-24", "25-44", "45-64", "65+", "Unknown"]
ROLES = ("victim", "suspect")


def _shares(counts: dict[str, int], total: int, order: list[str] | None = None) -> list[Share]:
    if order:
        labels = [k for k in order if k in counts] + sorted(k for k in counts if k not in order)
    else:  # largest first, with the unknown / unrecorded groups at the end
        missing = ("Unknown", "Other or not recorded")
        labels = sorted((k for k in counts if k not in missing), key=lambda k: -counts[k])
        labels += [k for k in missing if k in counts]
    return [
        Share(label=k, count=counts[k], share=round(100 * counts[k] / total, 1) if total else 0.0)
        for k in labels
    ]


async def get_demographics(
    session: AsyncSession,
    start_year: int,
    end_year: int,
    crime_type: str | None,
    borough: str | None,
) -> DemographicsResponse:
    filters = [cd.c.year.between(start_year, end_year)]
    if crime_type:
        filters.append(cd.c.crime_type_clean == crime_type)
    if borough:
        filters.append(cd.c.borough == borough)

    profiles: dict[str, dict[str, dict[str, int]]] = {r: {} for r in ROLES}
    totals = dict.fromkeys(ROLES, 0)
    for dim in ("age_group", "sex", "race"):
        rows = await session.execute(
            select(cd.c.role, cd.c[dim], func.sum(cd.c.complaints))
            .where(*filters)
            .group_by(cd.c.role, cd.c[dim])
        )
        for role, label, count in rows:
            if role in profiles:
                profiles[role].setdefault(dim, {})[label] = int(count)

    for role in ROLES:
        totals[role] = sum(profiles[role].get("sex", {}).values())

    def profile(role: str) -> RoleProfile:
        p, total = profiles[role], totals[role]
        return RoleProfile(
            age_group=_shares(p.get("age_group", {}), total, AGE_ORDER),
            sex=_shares(p.get("sex", {}), total),
            race=_shares(p.get("race", {}), total),
        )

    return DemographicsResponse(
        start_year=start_year,
        end_year=end_year,
        crime_type=crime_type,
        borough=borough,
        complaints=totals["victim"],
        victim=profile("victim"),
        suspect=profile("suspect"),
    )
