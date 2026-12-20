# Step 7 error analysis: trained query agent's pools, questions covered after one search

| measure | 1.5B_grpo | 1.5B_untrained |
|---|---|---|
| questions | 133 | 133 |
| worse | 19 | 12 |
| better | 6 | 12 |
| worse, now F1 = 0 | 9 | 3 |
| switched to an entity first named in query 2 or 3 | 9 | 6 |
| switches worse / better | 7 / 2 | 3 / 2 |
| mean F1 change on switches | -42.8 | 0.2 |

## The trained reader's worsened answers

| gold | answer t1 | answer t3 | query 2 | query 3 |
|---|---|---|---|---|
| theory of direct scattering and inverse scattering | The theory of direct scattering | diffraction | Emil Wolf advanced the theory of coherence properties | Emil Wolf advanced the theory of diffraction |
| 2027 Fairmount Avenue | 2027 Fairmount Avenue | 2027 Fairmount Avenue between Corinthian Avenue and North 22nd Street | Eastern State Penitentiary Philadelphia Pennsylvania | Eastern State Penitentiary Philadelphia Pennsylvania |
| Nicolas Vanier | Nicolas Vanier | Christian Duguay | Nicolas Vanier | Christian Duguay directed Belle and Sebastian film |
| Campbellsville University | Campbellsville University | Tulsa University | Pearl High School | Rick Stansbury at Mississippi State |
| Justin Spitzer | Justin Spitzer | Van Partible | NBC Superstore | Johnny Pemberton in Superstore |
| Mickey Gilley | Mickey Gilley | Sherwood Cryer | Gilley's Club | Urban Cowboy |
| American-born | American-born driver | The only American-born driver to win the Formula One World Drivers' Championship | Bill Pollack won the Pebble Beach race in | What distinction about his birth makes the contemporary |
| Steeles Avenue | Steeles Avenue | Redlea Avenue | Pacific Mall and Splendid China Mall are bordered | Pacific Mall and Splendid China Mall are bordered |
| GE Appliances | GE Appliances | Hotpoint | Haier has North American rights to Hotpoint | Haier has North American rights to Whirlpool |
| McLean, Virginia | McLean, Virginia | McLean | Booz Allen Hamilton Inc is headquartered in McLean | Booz Allen Hamilton Inc is headquartered in Virginia |
| 1,925 yards | 1,925 yards | 1,925 | Adrian Peterson got 1 925 yards during his | Adrian Peterson got 1 925 yards during his |
| 26–30 August 1914 | August 1914 | 1914 | Tannenberg and Masurian Lakes 1914 | Russian armies at Tannenberg and Masurian Lakes |
| Every Rose Has Its Thorn | "Every Rose Has Its Thorn" | Be the One | Poison | Bret Michaels Rock of Love |
| WAMC | WAMC | NPR WAMC | NPR WAMC | WAMC the Albany New York affiliate of NPR |
| United Holy Salvation Army and Uganda Christian Army/Movement | United Holy Salvation Army | Lord's Resistance Army | Joseph Kony's LRA | Joseph Kony |
| Orlando Magic | Orlando Magic | Chicago Bulls | Chicago Bulls | Chicago Bulls |
| Warrnambool, Victoria | Warrnambool, Victoria | Alice Springs | Alice Springs | Dave Hughes |
| Debbie Harry | Debbie Harry | Cyndi Lauper | J P Doherty toured with Debbie Harry on | Cyndi Lauper toured with J P Doherty on |
| Polka | Polka | Amsterdam Polka | Amsterdam Polka composer Philip Green Bohemia Czech Republic | Pierement Waltz composer Philip Green Bohemia Czech Republic |

