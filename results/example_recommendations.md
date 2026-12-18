# Example recommendations

Three users (few, typical and many ratings). Model: MF + popularity (α=0.5). Movies already rated are never recommended.

### User 451 (31 past ratings)

**Favourite past movies**

| title                                      | genres                                      |   rating |
|:-------------------------------------------|:--------------------------------------------|---------:|
| Time to Kill, A (1996)                     | Drama|Thriller                              |        5 |
| Truth About Cats & Dogs, The (1996)        | Comedy|Romance                              |        5 |
| Fargo (1996)                               | Comedy|Crime|Drama|Thriller                 |        5 |
| Rumble in the Bronx (Hont faan kui) (1995) | Action|Adventure|Comedy|Crime               |        5 |
| Leaving Las Vegas (1995)                   | Drama|Romance                               |        5 |
| Sense and Sensibility (1995)               | Drama|Romance                               |        5 |
| Toy Story (1995)                           | Adventure|Animation|Children|Comedy|Fantasy |        5 |
| Twelve Monkeys (a.k.a. 12 Monkeys) (1995)  | Mystery|Sci-Fi|Thriller                     |        5 |

**Top 10 recommendations (MF + popularity (α=0.5))**

|   rank | title                                                | genres                      |   predicted rating |
|-------:|:-----------------------------------------------------|:----------------------------|-------------------:|
|      1 | Shawshank Redemption, The (1994)                     | Crime|Drama                 |               4.72 |
|      2 | Pulp Fiction (1994)                                  | Comedy|Crime|Drama|Thriller |               4.68 |
|      3 | Schindler's List (1993)                              | Drama|War                   |               4.75 |
|      4 | Silence of the Lambs, The (1991)                     | Crime|Horror|Thriller       |               4.57 |
|      5 | Forrest Gump (1994)                                  | Comedy|Drama|Romance|War    |               4.46 |
|      6 | American Beauty (1999)                               | Drama|Romance               |               4.68 |
|      7 | Fight Club (1999)                                    | Action|Crime|Drama|Thriller |               4.64 |
|      8 | Usual Suspects, The (1995)                           | Crime|Mystery|Thriller      |               4.59 |
|      9 | Matrix, The (1999)                                   | Action|Sci-Fi|Thriller      |               4.34 |
|     10 | Amelie (Fabuleux destin d'Amélie Poulain, Le) (2001) | Comedy|Romance              |               4.76 |

### User 86 (63 past ratings)

**Favourite past movies**

| title                                        | genres                              |   rating |
|:---------------------------------------------|:------------------------------------|---------:|
| Mr. & Mrs. Smith (2005)                      | Action|Adventure|Comedy|Romance     |      5   |
| Partly Cloudy (2009)                         | Animation|Children|Comedy|Fantasy   |      4.5 |
| Coraline (2009)                              | Animation|Fantasy|Thriller          |      4.5 |
| Ocean's Eleven (2001)                        | Crime|Thriller                      |      4.5 |
| Bourne Identity, The (2002)                  | Action|Mystery|Thriller             |      4.5 |
| Eternal Sunshine of the Spotless Mind (2004) | Drama|Romance|Sci-Fi                |      4.5 |
| Matrix, The (1999)                           | Action|Sci-Fi|Thriller              |      4.5 |
| Finding Nemo (2003)                          | Adventure|Animation|Children|Comedy |      4.5 |

**Top 10 recommendations (MF + popularity (α=0.5))**

|   rank | title                                                                          | genres                                          |   predicted rating |
|-------:|:-------------------------------------------------------------------------------|:------------------------------------------------|-------------------:|
|      1 | Silence of the Lambs, The (1991)                                               | Crime|Horror|Thriller                           |               4.23 |
|      2 | Pulp Fiction (1994)                                                            | Comedy|Crime|Drama|Thriller                     |               4.14 |
|      3 | Usual Suspects, The (1995)                                                     | Crime|Mystery|Thriller                          |               4.25 |
|      4 | Princess Bride, The (1987)                                                     | Action|Adventure|Comedy|Fantasy|Romance         |               4.36 |
|      5 | Fargo (1996)                                                                   | Comedy|Crime|Drama|Thriller                     |               4.22 |
|      6 | Raiders of the Lost Ark (Indiana Jones and the Raiders of the Lost Ark) (1981) | Action|Adventure                                |               4.14 |
|      7 | Lion King, The (1994)                                                          | Adventure|Animation|Children|Drama|Musical|IMAX |               4.2  |
|      8 | Schindler's List (1993)                                                        | Drama|War                                       |               4.09 |
|      9 | Godfather, The (1972)                                                          | Crime|Drama                                     |               4.09 |
|     10 | Terminator 2: Judgment Day (1991)                                              | Action|Sci-Fi                                   |               4.01 |

### User 517 (360 past ratings)

**Favourite past movies**

| title                              | genres                                    |   rating |
|:-----------------------------------|:------------------------------------------|---------:|
| Holiday Inn (1942)                 | Comedy|Musical                            |        5 |
| Four Weddings and a Funeral (1994) | Comedy|Romance                            |        5 |
| Up (2009)                          | Adventure|Animation|Children|Drama        |        5 |
| Polar Express, The (2004)          | Adventure|Animation|Children|Fantasy|IMAX |        5 |
| Back to the Future (1985)          | Adventure|Comedy|Sci-Fi                   |        5 |
| Sound of Music, The (1965)         | Musical|Romance                           |        5 |
| Fantasia (1940)                    | Animation|Children|Fantasy|Musical        |        5 |
| Jungle Book, The (1967)            | Animation|Children|Comedy|Musical         |        5 |

**Top 10 recommendations (MF + popularity (α=0.5))**

|   rank | title                                                                          | genres                      |   predicted rating |
|-------:|:-------------------------------------------------------------------------------|:----------------------------|-------------------:|
|      1 | Star Wars: Episode VI - Return of the Jedi (1983)                              | Action|Adventure|Sci-Fi     |               3.29 |
|      2 | Star Wars: Episode V - The Empire Strikes Back (1980)                          | Action|Adventure|Sci-Fi     |               3.24 |
|      3 | Lord of the Rings: The Two Towers, The (2002)                                  | Adventure|Fantasy           |               3.26 |
|      4 | Pulp Fiction (1994)                                                            | Comedy|Crime|Drama|Thriller |               3.02 |
|      5 | Goodfellas (1990)                                                              | Crime|Drama                 |               3.43 |
|      6 | Raiders of the Lost Ark (Indiana Jones and the Raiders of the Lost Ark) (1981) | Action|Adventure            |               3.16 |
|      7 | Lord of the Rings: The Fellowship of the Ring, The (2001)                      | Adventure|Fantasy           |               3.1  |
|      8 | Terminator 2: Judgment Day (1991)                                              | Action|Sci-Fi               |               3.02 |
|      9 | Terminator, The (1984)                                                         | Action|Sci-Fi|Thriller      |               3.27 |
|     10 | Dances with Wolves (1990)                                                      | Adventure|Drama|Western     |               3.15 |

